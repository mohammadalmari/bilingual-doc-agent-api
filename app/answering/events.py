"""
The stream contract: the five events a question produces, and their shapes.

The web app is built against these, and the eval harness reads the same
events, so a change here is a change for both. Each class is the `data` of
one server-sent event; its `event` attribute is the event's name.
"""

import uuid
from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, Field


class PageLocator(BaseModel):
    """A place in a PDF document: one page."""

    # Told apart from a sheet locator by this field (ADR 1).
    type: Literal["page"] = "page"
    # The physical page, from 1: what a viewer opens.
    page: int
    # What the document calls that page, to show a person. None when the PDF
    # defines no labels.
    page_label: str | None


class SheetLocator(BaseModel):
    """A place in a spreadsheet document: rows of one sheet."""

    type: Literal["sheet"] = "sheet"
    # The sheet's name, as the workbook gives it.
    sheet: str
    # The rows, as the spreadsheet numbers them, both included. For an
    # answer computed from a table (a total, a count), every row of it.
    first_row: int
    last_row: int


type Locator = Annotated[PageLocator | SheetLocator, Field(discriminator="type")]


class DocumentTitle(BaseModel):
    """A document's title in each language it has one in. At least one is set."""

    en: str | None
    ar: str | None


class Citation(BaseModel):
    """What one passage handle stands for."""

    handle: str
    document_id: str
    document_title: DocumentTitle
    locator: Locator
    # The start of the cited passage, for a preview.
    snippet: str


class Sentence(BaseModel):
    """One sentence of an answer and the handles of the passages it rests on."""

    text: str
    handles: list[str]


class ReportSection(BaseModel):
    """One section of a report: its heading and its paragraphs, each cited."""

    heading: str
    # Each paragraph with the handles of the passages it rests on: at least one.
    paragraphs: list[Sentence]


class Report(BaseModel):
    """A drafted report: the sections the documents support, in order."""

    sections: list[ReportSection]


class Usage(BaseModel):
    """Tokens the chat model counted for this answer."""

    input_tokens: int
    output_tokens: int


class StatusEvent(BaseModel):
    """Which step is running."""

    event: ClassVar[str] = "status"

    # `querying`: a query is running over an extracted table. `summarizing`:
    # a document's pages are being read for its summary.
    step: Literal["searching", "querying", "summarizing", "answering"]
    # For `summarizing` only: how many of the document's pages (a
    # spreadsheet's sheets) have been read, of how many. None for the
    # other steps.
    done: int | None = None
    total: int | None = None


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
    # The conversation this answer was kept in: sent with the next question,
    # it makes that one a follow-up. None only where nothing is kept (the
    # eval harness); the question endpoint always sets it.
    thread_id: uuid.UUID | None = None
    # Set only for a drafted report: `answer` is then its Markdown, and
    # `sentences` its paragraphs in order, one entry each. None for an
    # answer and for a refusal.
    report: Report | None = None


class ErrorEvent(BaseModel):
    """The question could not be answered. The message is safe to show."""

    event: ClassVar[str] = "error"

    message: str


type AnswerEvent = StatusEvent | TokenEvent | CitationEvent | FinalEvent | ErrorEvent
