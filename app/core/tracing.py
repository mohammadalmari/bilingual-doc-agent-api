"""
Tracing of questions, when the operator turns it on (``FASTAPI_TRACING``).

The route opens one trace per question (`Tracer.question`); the steps under
it are recorded where they run: retrieval and re-ranking with `step`, every
call of the chat model and every step of the agent's graph by a LangChain
callback the trace puts in place for the question's duration.

This module imports nothing of Langfuse. With tracing off the tracer is the
`Tracer` here, which does nothing, and `step` outside a traced question (the
eval harness, the tests, tracing off) is a no-op: no tracing code path sends
anything, and Langfuse is never loaded. ``app.core.langfuse`` is imported
only when tracing is on.
"""

from collections.abc import Generator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from typing import Annotated, Literal, cast

from fastapi import Depends, Request

from app.core.settings import Settings

# What a step is shown as: a retriever for a search of the documents, a
# tool for a tool the model called, a span for anything else.
type StepKind = Literal["span", "retriever", "tool"]


class QuestionTrace:
    """One question's trace, as the route sees it. This one records nothing."""

    def finish(self, output: Mapping[str, object], *, failed: bool = False) -> None:
        """What the question ended in: its answer, or that it failed."""


class Tracer:
    """Tracing off: every question runs exactly as it would without it."""

    @contextmanager
    def question(self, question: str) -> Generator[QuestionTrace]:
        """The trace of one question, open for as long as it is answered."""
        yield QuestionTrace()

    def step(self, name: str, kind: StepKind) -> AbstractContextManager[object]:
        """A step of the open question's trace."""
        return nullcontext()

    def shutdown(self) -> None:
        """Send what is left, before the process ends."""


# The tracer of the question being answered in this context, if it is traced.
current: ContextVar[Tracer | None] = ContextVar("current_tracer", default=None)


def step(name: str, kind: StepKind = "span") -> AbstractContextManager[object]:
    """
    A step of the question being answered, if it is traced; otherwise
    nothing. Called where the work is, without a tracer to hand.
    """
    tracer = current.get()
    return nullcontext() if tracer is None else tracer.step(name, kind)


def build_tracer(settings: Settings) -> Tracer:
    """The tracer the settings ask for. Building it sends nothing."""
    if not settings.tracing:
        return Tracer()
    # Only now: with tracing off, Langfuse and its exporter are never loaded.
    from app.core.langfuse import LangfuseTracer

    return LangfuseTracer(settings)


def get_tracer(request: Request) -> Tracer:
    """The app's one tracer, made by the lifespan in ``app.main``."""
    # `app.state` is untyped; the lifespan is the only thing that sets this.
    return cast(Tracer, request.app.state.tracer)


TracerDep = Annotated[Tracer, Depends(get_tracer)]
