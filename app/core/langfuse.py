"""
Tracing in a self-hosted Langfuse. Imported only when tracing is on
(``app.core.tracing.build_tracer``).

Each question is one trace: a root observation the route opens, and under
it the agent's graph and every call of the chat model, recorded by
Langfuse's LangChain callback, and the retrieval and re-ranking steps the
code marks with ``app.core.tracing.step``.

The callback reaches every model call through a LangChain configure hook,
not through each call's config: several calls pass callbacks of their own,
which would replace one passed down.

Each model call's cost is priced here from ``evals/prices.toml``, the table
the eval harness uses, and sent with its tokens; Langfuse's own price list
knows neither the newest hosted models nor a local one. A local model is
priced at zero there, so its calls show a cost of zero beside their tokens
and latency.

Spans go out from a background thread in batches. Langfuse being down
costs the traces, never a question.
"""

import logging
from collections.abc import Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from typing import Any, override
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.tracers.context import register_configure_hook
from langfuse import Langfuse, LangfuseSpan
from langfuse.langchain import CallbackHandler
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter

from app.core.settings import Settings
from app.core.tracing import QuestionTrace, StepKind, Tracer, current
from app.evals.prices import Price, PriceError, load_price

logger = logging.getLogger(__name__)

# The callback of the question being answered in this context. LangChain
# adds it to every run it starts here, nested under the run that started it.
_callback: ContextVar[BaseCallbackHandler | None] = ContextVar("langfuse_callback", default=None)
register_configure_hook(_callback, inheritable=True)


class PricedCallbackHandler(CallbackHandler):
    """Langfuse's LangChain callback, with each model call's cost added."""

    def __init__(self, *, public_key: str, price: Price | None) -> None:
        super().__init__(public_key=public_key)
        self._price = price

    @override
    def on_llm_end(
        self, response: LLMResult, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any
    ) -> Any:
        # Before the callback's own handling, which ends the observation.
        generation = self._runs.get(run_id)
        counted = _token_counts(response)
        if generation is not None and counted is not None and self._price is not None:
            input_tokens, output_tokens = counted
            input_cost = input_tokens * self._price.input / 1_000_000
            output_cost = output_tokens * self._price.output / 1_000_000
            generation.update(
                cost_details={
                    "input": input_cost,
                    "output": output_cost,
                    "total": input_cost + output_cost,
                }
            )
        return super().on_llm_end(response, run_id=run_id, parent_run_id=parent_run_id, **kwargs)


def _token_counts(response: LLMResult) -> tuple[int, int] | None:
    """The input and output tokens the model's reply counted, if it counted them."""
    for generations in reversed(response.generations):
        for generation in reversed(generations):
            if isinstance(generation, ChatGeneration) and isinstance(generation.message, AIMessage):
                usage = generation.message.usage_metadata
                if usage is not None:
                    return usage["input_tokens"], usage["output_tokens"]
    return None


class _LangfuseQuestionTrace(QuestionTrace):
    def __init__(self, root: LangfuseSpan) -> None:
        self._root = root

    @override
    def finish(self, output: Mapping[str, object], *, failed: bool = False) -> None:
        if failed:
            self._root.update(output=dict(output), level="ERROR", status_message="failed")
        else:
            self._root.update(output=dict(output))


class LangfuseTracer(Tracer):
    """Every question a trace in the Langfuse project the settings name."""

    def __init__(self, settings: Settings, *, span_exporter: SpanExporter | None = None) -> None:
        if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
            # The settings refuse tracing without both.
            raise ValueError("Tracing needs LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")
        self._public_key = settings.langfuse_public_key
        self._client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_base_url,
            # A provider of its own, not the process's global one: nothing
            # else in the process is sent to Langfuse, and nothing of
            # Langfuse's is sent anywhere else.
            tracer_provider=TracerProvider(),
            span_exporter=span_exporter,
        )
        try:
            self._price: Price | None = load_price(settings.chat_model)
        except PriceError as error:
            # Tracing is for seeing what questions cost, but a missing price
            # is no reason to stop answering them.
            logger.warning("Model calls are traced without a cost: %s", error)
            self._price = None

    @override
    @contextmanager
    def question(self, question: str) -> Generator[QuestionTrace]:
        with self._client.start_as_current_observation(
            name="question", as_type="span", input={"question": question}
        ) as root:
            callback = PricedCallbackHandler(public_key=self._public_key, price=self._price)
            callback_token = _callback.set(callback)
            tracer_token = current.set(self)
            try:
                yield _LangfuseQuestionTrace(root)
            finally:
                try:
                    current.reset(tracer_token)
                    _callback.reset(callback_token)
                except ValueError:
                    # A stream closed from another context than the one it
                    # ran in (its client gone): the question's context is
                    # gone with it, and nothing is left set.
                    pass

    @override
    def step(self, name: str, kind: StepKind) -> AbstractContextManager[object]:
        return self._client.start_as_current_observation(name=name, as_type=kind)

    def flush(self) -> None:
        """Send every trace ended so far, now rather than with the next batch."""
        self._client.flush()

    @override
    def shutdown(self) -> None:
        self._client.shutdown()
