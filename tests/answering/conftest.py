"""
Fixtures for the answering tests: a chat model that says what the test
scripted.

The model is asked four kinds of thing. The answer, and a table's query,
are recorded in `prompts`: one entry per call of the answer model, which is
what the tests count. Which tool to call (free tool choice) and whether a
question is one for a table (the fixed router) are the agent's decisions,
recorded apart in `decisions`. Rewriting a follow-up into a standalone
question is recorded in `rewrites_asked`. A report's plan and the writing
of each of its sections are recorded in `plans_asked` and `sections_asked`.
A summary's notes on each run of pages are recorded in `notes_asked`; the
summary itself is written as an answer is, from `script`, and recorded in
`prompts`.
"""

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, override

import pytest
from fastapi import FastAPI
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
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

# How the app shows a follow-up and its conversation when it asks for the
# standalone question. The fake reads the conversation to rewrite, as a
# model does.
_SHOWN_CONVERSATION = re.compile(r"<conversation>\n(.*)\n</conversation>", re.DOTALL)
_SHOWN_FOLLOW_UP = re.compile(r"^Follow-up: (.*)$", re.MULTILINE)

# How the app names the report section it asks the model to write.
_SHOWN_SECTION = re.compile(r"^Section: (.*)$", re.MULTILINE)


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
    # The router's reply. None: "table" when `sql` is scripted, else "documents".
    route: str | None = None
    # Raised in place of a tool call or a route, and nowhere else.
    decision_error: Exception | None = None
    # The tools it calls with free tool choice: one list of (tool, arguments)
    # per time it is asked, and none once the list runs out. None: search
    # the question as asked, then query with `sql` if it is scripted.
    tool_calls: list[list[tuple[str, dict[str, Any]]]] | None = None
    # What the answer model was asked, one entry per call: answers and
    # table queries.
    prompts: list[str] = Field(default_factory=list)
    # What the agent's decisions were made from, one entry per call.
    decisions: list[str] = Field(default_factory=list)
    # How it rewrites a follow-up: (a phrase, the standalone question). The
    # first whose phrase is in the conversation it is shown is written;
    # with none, the follow-up as it was asked.
    rewrites: list[tuple[str, str]] = Field(default_factory=list)
    # Sent as it is in place of a rewrite, for replies no schema allows.
    raw_rewrite: str | None = None
    # What each rewrite was asked from, one entry per call.
    rewrites_asked: list[str] = Field(default_factory=list)
    # A report's plan: (heading, search) per section.
    report_plan: list[tuple[str, str]] = Field(default_factory=list)
    # Sent as it is in place of the plan, for replies no schema allows.
    raw_plan: str | None = None
    # What it writes for each section, by heading: one Say per paragraph,
    # citing the shown passage that holds each phrase (none if no passage
    # does). A heading not here is written with no paragraphs.
    report_sections: dict[str, list[Say]] = Field(default_factory=dict)
    # Sent as it is in place of every section, for replies no schema allows.
    raw_section: str | None = None
    # Why it says it stopped writing a report's plan, and each section.
    plan_finish_reason: str = "stop"
    section_finish_reason: str = "stop"
    # What each plan and each section was asked from, one entry per call.
    plans_asked: list[str] = Field(default_factory=list)
    sections_asked: list[str] = Field(default_factory=list)
    # A summary's notes: each Say is written for a run of pages that shows
    # a passage holding one of its phrases, citing those passages, and its
    # `handles` as given. Says with no phrase are written for every run.
    summary_notes: list[Say] = Field(default_factory=list)
    # What each run of pages' notes were asked from, one entry per call.
    notes_asked: list[str] = Field(default_factory=list)
    # Why it says it stopped writing a run of pages' notes.
    notes_finish_reason: str = "stop"
    # What this copy of the model is for: set by `bind_tools` and by asking
    # for the router's or the rewrite's schema.
    role: Literal["answer", "route", "tools", "rewrite", "plan", "section", "notes"] = "answer"

    @property
    @override
    def _llm_type(self) -> str:
        return "scripted"

    @override
    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        if isinstance(schema, dict) and schema.get("title") == "Route":
            # A shallow copy: the lists that record calls are the same lists.
            return self.model_copy(update={"role": "route"}) | JsonOutputParser()
        if isinstance(schema, dict) and schema.get("title") == "StandaloneQuestion":
            return self.model_copy(update={"role": "rewrite"}) | JsonOutputParser()
        if isinstance(schema, dict) and schema.get("title") == "ReportPlan":
            return self.model_copy(update={"role": "plan"}) | JsonOutputParser()
        if isinstance(schema, dict) and schema.get("title") == "ReportSection":
            return self.model_copy(update={"role": "section"}) | JsonOutputParser()
        if isinstance(schema, dict) and schema.get("title") == "SummaryNotes":
            return self.model_copy(update={"role": "notes"}) | JsonOutputParser()
        return self | JsonOutputParser()

    @override
    def bind_tools(self, tools: Any, **kwargs: Any) -> Runnable[LanguageModelInput, AIMessage]:
        return self.model_copy(update={"role": "tools"})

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
        finish_reason = self.finish_reason
        if self.role == "rewrite":
            self.rewrites_asked.append(prompt)
        elif self.role == "notes":
            self.notes_asked.append(prompt)
            finish_reason = self.notes_finish_reason
        elif self.role in ("plan", "section"):
            (self.plans_asked if self.role == "plan" else self.sections_asked).append(prompt)
            finish_reason = (
                self.plan_finish_reason if self.role == "plan" else self.section_finish_reason
            )
        elif self.role != "answer":
            self.decisions.append(prompt)
            if self.decision_error is not None:
                raise self.decision_error
            if self.role == "tools":
                yield self._tool_calls(messages)
                return
        else:
            self.prompts.append(prompt)
        if self.error is not None:
            raise self.error

        reply = self._text_reply(prompt)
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
                response_metadata={"normalized_finish_reason": finish_reason},
                chunk_position="last",
            )
        )

    def _tool_calls(self, messages: list[BaseMessage]) -> ChatGenerationChunk:
        """The tool calls of this round, as one reply."""
        asked = sum(isinstance(message, AIMessage) for message in messages)
        if self.tool_calls is not None:
            rounds = self.tool_calls
        else:
            question = next(m.content for m in messages if isinstance(m, HumanMessage))
            rounds = [[("search_documents", {"question": question})]]
            if self.sql is not None:
                rounds.append([("query_table", {"sql": self.sql})])
        calls = rounds[asked] if asked < len(rounds) else []
        return ChatGenerationChunk(
            message=AIMessageChunk(
                content="" if calls else "Found enough.",
                tool_call_chunks=[
                    {
                        "name": name,
                        "args": json.dumps(arguments, ensure_ascii=False),
                        "id": f"call_{asked}_{index}",
                        "index": index,
                    }
                    for index, (name, arguments) in enumerate(calls)
                ],
                usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
                response_metadata={"normalized_finish_reason": self.finish_reason},
                chunk_position="last",
            )
        )

    def _text_reply(self, prompt: str) -> str:
        """What the model writes, as text: a route, a rewrite, a query or an answer."""
        if self.role == "route":
            route = self.route or ("table" if self.sql is not None else "documents")
            return json.dumps({"route": route})
        if self.role == "rewrite":
            return self._rewrite(prompt)
        if self.role == "plan":
            if self.raw_plan is not None:
                return self.raw_plan
            planned = [
                {"heading": heading, "search": search} for heading, search in self.report_plan
            ]
            return json.dumps({"sections": planned}, ensure_ascii=False)
        if self.role == "section":
            return self._section(prompt)
        if self.role == "notes":
            return self._notes(prompt)
        if _SHOWN_TABLE.search(prompt):
            assert self.sql is not None, "The model was asked for a query: script its `sql`"
            return json.dumps({"sql": self.sql}, ensure_ascii=False)
        if self.raw_reply is not None:
            return self.raw_reply
        return self._reply(prompt)

    def _section(self, prompt: str) -> str:
        if self.raw_section is not None:
            return self.raw_section
        heading = _SHOWN_SECTION.search(prompt)
        assert heading, "The model was asked to write a section, but shown no heading"
        shown = shown_passages(prompt)
        paragraphs = []
        for say in self.report_sections.get(heading.group(1), []):
            cited = [
                handle
                for phrase in say.citing
                for handle in [next((h for h, text in shown if phrase in text), None)]
                if handle is not None
            ]
            paragraphs.append({"text": say.text, "handles": [*cited, *say.handles]})
        return json.dumps({"paragraphs": paragraphs}, ensure_ascii=False)

    def _notes(self, prompt: str) -> str:
        shown = shown_passages(prompt)
        sentences = []
        for say in self.summary_notes:
            cited = [handle for phrase in say.citing for handle, text in shown if phrase in text]
            if say.citing and not cited:
                continue
            sentences.append({"text": say.text, "handles": [*cited, *say.handles]})
        return json.dumps({"sentences": sentences}, ensure_ascii=False)

    def _rewrite(self, prompt: str) -> str:
        if self.raw_rewrite is not None:
            return self.raw_rewrite
        conversation = _SHOWN_CONVERSATION.search(prompt)
        follow_up = _SHOWN_FOLLOW_UP.search(prompt)
        assert conversation and follow_up, "The model was asked to rewrite, but shown no follow-up"
        question = next(
            (standalone for phrase, standalone in self.rewrites if phrase in conversation.group(1)),
            follow_up.group(1),
        )
        return json.dumps({"question": question}, ensure_ascii=False)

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
