"""
The stream contract: the five events a question produces, and their shapes.

The web app is built against these, and the eval harness reads the same
events, so a change here is a change for both. Each class is the `data` of
one server-sent event; its `event` attribute is the event's name.
"""

from typing import ClassVar, Literal

from pydantic import BaseModel


class PageLocator(BaseModel):
    """A place in a PDF document: one page."""

    # Sheets get a second locator type, told apart by this field (ADR 1).
    type: Literal["page"] = "page"
    # The physical page, from 1: what a viewer opens.
    page: int
    # What the document calls that page, to show a person. None when the PDF
    # defines no labels.
    page_label: str | None


class DocumentTitle(BaseModel):
    """A document's title in each language it has one in. At least one is set."""

    en: str | None
    ar: str | None


class Citation(BaseModel):
    """What one passage handle stands for."""

    handle: str
    document_id: str
    document_title: DocumentTitle
    locator: PageLocator
    # The start of the cited passage, for a preview.
    snippet: str


class Sentence(BaseModel):
    """One sentence of an answer and the handles of the passages it rests on."""

    text: str
    handles: list[str]


class Usage(BaseModel):
    """Tokens the chat model counted for this answer."""

    input_tokens: int
    output_tokens: int


class StatusEvent(BaseModel):
    """Which step is running."""

    event: ClassVar[str] = "status"

    step: Literal["searching", "answering"]


class TokenEvent(BaseModel):
    """A piece of answer text. The pieces, joined, are the answer so far."""

    event: ClassVar[str] = "token"

    text: str


class CitationEvent(Citation):
    """A citation of the sentence that was just streamed."""

    event: ClassVar[str] = "citation"


class FinalEvent(BaseModel):
    """
    The complete answer, or a refusal. It replaces whatever text was
    streamed: a sentence whose citations did not hold is in the stream but
    not here, and a refusal replaces the streamed answer whole.
    """

    event: ClassVar[str] = "final"

    # True when the documents do not contain the answer. `answer` then says
    # so in the language of the question, and there are no sentences and no
    # citations.
    refusal: bool
    answer: str
    sentences: list[Sentence]
    # Each handle the answer uses, once.
    citations: list[Citation]
    # None when the model reported no counts.
    usage: Usage | None


class ErrorEvent(BaseModel):
    """The question could not be answered. The message is safe to show."""

    event: ClassVar[str] = "error"

    message: str


type AnswerEvent = StatusEvent | TokenEvent | CitationEvent | FinalEvent | ErrorEvent
