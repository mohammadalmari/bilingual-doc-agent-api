"""
Fixtures for the answering tests: a chat model that says what the test
scripted.
"""

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, override

import pytest
from fastapi import FastAPI
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from app.answering.chat_model import get_chat_model

# The reply is streamed a few characters at a time, so that a sentence, a
# handle or an Arabic word is as likely to arrive in halves as it is from a
# real model.
_PIECE = 7

# How the app shows a passage to the model. The one place the tests know the
# prompt's layout: the fake has to read the passages to cite one, as a model
# does. If the layout changes, this fails loudly and is all there is to fix.
_SHOWN_PASSAGE = re.compile(r'<passage handle="([^"]+)">\n(.*?)\n</passage>', re.DOTALL)


# How the app shows an extracted table when it asks for a query. The fake
# answers such a prompt with its `sql`.
_SHOWN_TABLE = re.compile(r'<table name="[^"]+">')


def shown_passages(prompt: str) -> list[tuple[str, str]]:
    """The passages a prompt shows, as (handle, text), in order."""
    return [(str(handle), str(text)) for handle, text in _SHOWN_PASSAGE.findall(prompt)]


def passage_tags(prompt: str) -> int:
    """
    How many times a prompt opens a passage, read as loosely as a model
    reads: wherever the tag stands and however it is spaced or cased.
    """
    return len(re.findall(r"<\s*passage\b", prompt, re.IGNORECASE))


@dataclass(frozen=True)
class Say:
    """One sentence for the scripted model to write."""

    text: str
    # Phrases from the documents. For each, the model cites the passage it
    # was shown that contains the phrase, which is what a model that read
    # the passages would do.
    citing: tuple[str, ...] = ()
    # Handles written exactly as given, whether or not they were shown.
    handles: tuple[str, ...] = ()


class ScriptedChatModel(BaseChatModel):
    """
    Stands in for the chat model. Replies with the scripted sentences as one
    JSON object, streamed as text: how a provider's structured output arrives.
    """

    script: list[Say] = Field(default_factory=list)
    # What the model says of the passages: false when they do not answer.
    answerable: bool = True
    # What the model writes when asked a second time, after an answer with
    # an uncited sentence. None: the same script again.
    retry_script: list[Say] | None = None
    # The flag on that second reply. None: the same as the first.
    retry_answerable: bool | None = None
    # Sent as it is, in place of the script, for replies no schema allows.
    raw_reply: str | None = None
    # Why the model says it stopped: "stop" for a normal end, "length" when
    # the output limit cut it off.
    finish_reason: str = "stop"
    # False for a model that reports neither token counts nor why it
    # stopped, as some local ones do not.
    reports: bool = True
    # The query it writes when shown a table (the table path). None: a
    # test that does not expect to be asked for one.
    sql: str | None = None
    # Raised in place of replying.
    error: Exception | None = None
    # What the model was asked, one entry per call.
    prompts: list[str] = Field(default_factory=list)

    @property
    @override
    def _llm_type(self) -> str:
        return "scripted"

    @override
    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        return self | JsonOutputParser()

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("The scripted chat model only streams")

    @override
    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        prompt = "\n".join(str(message.content) for message in messages)
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error

        if _SHOWN_TABLE.search(prompt):
            assert self.sql is not None, "The model was asked for a query: script its `sql`"
            reply = json.dumps({"sql": self.sql}, ensure_ascii=False)
        elif self.raw_reply is not None:
            reply = self.raw_reply
        else:
            reply = self._reply(prompt)
        # An empty reply is still one, empty, last piece.
        pieces = [reply[start : start + _PIECE] for start in range(0, len(reply), _PIECE)] or [""]
        for piece in pieces[:-1]:
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
        if not self.reports:
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=pieces[-1], chunk_position="last")
            )
            return
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=pieces[-1],
                usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
                response_metadata={"normalized_finish_reason": self.finish_reason},
                chunk_position="last",
            )
        )

    def _reply(self, prompt: str) -> str:
        shown = shown_passages(prompt)
        assert shown, "The scripted model found no passages in its prompt"
        # This call's prompt is already counted: one means the first call
        # for an answer. A call for a table's query is not one.
        answer_calls = sum(1 for asked in self.prompts if not _SHOWN_TABLE.search(asked))
        script = (
            self.script
            if answer_calls == 1
            else (self.retry_script if self.retry_script is not None else self.script)
        )
        sentences = []
        for say in script:
            cited = [
                next(handle for handle, passage in shown if phrase in passage)
                for phrase in say.citing
            ]
            sentences.append({"text": say.text, "handles": [*cited, *say.handles]})
        # Not ASCII-escaped: Arabic goes out as Arabic, as it does from a model.
        answerable = self.answerable
        if answer_calls > 1 and self.retry_answerable is not None:
            answerable = self.retry_answerable
        reply = {"answerable": answerable, "sentences": sentences}
        return json.dumps(reply, ensure_ascii=False)


@pytest.fixture
def chat_model(app: FastAPI) -> ScriptedChatModel:
    """The chat model the app under test will use. Set its `script`."""
    model = ScriptedChatModel()
    app.dependency_overrides[get_chat_model] = lambda: model
    return model
