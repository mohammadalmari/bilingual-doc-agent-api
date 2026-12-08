"""Small helpers and constants shared by the test modules."""

import json
import math
import re
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from httpx import AsyncClient

from app.ingestion.embedder import EmbeddingKind
from app.ingestion.extract import DocumentDetails
from app.ingestion.models import Page
from app.ingestion.text import FullTextConfigurations, normalise

# Written out rather than imported from the app: if a path changed by
# accident, the tests should notice.
HEALTH = "/health"
QUESTIONS = "/questions"
DOCUMENTS = "/documents"
CONVERSATIONS = "/conversations"


def sheet_rows_path(document_id: str, sheet: str) -> str:
    """Where the rows of a document's sheet are asked for."""
    return f"{DOCUMENTS}/{document_id}/sheets/{sheet}/rows"


# The service credential every app in the tests is built with, which the
# shared client sends. Not the development default: that is checked to be
# the default on its own.
SERVICE_TOKEN = "test-service-token"


def bearer(token: str) -> dict[str, str]:
    """The header the web app sends the service credential in."""
    return {"Authorization": f"Bearer {token}"}


# Nothing listens on port 1, so connecting is refused at once.
UNREACHABLE_DATABASE_URL = "postgresql+psycopg://nobody@127.0.0.1:1/nowhere"

# The English fixture document. tests/fixtures/make_english_report.py wrote
# the PDF and says what is on which page.
ENGLISH_REPORT_PDF = Path(__file__).parent / "fixtures" / "english-report.pdf"
ENGLISH_REPORT_TITLE = "Example Water Authority Annual Report 2023"
ENGLISH_REPORT = DocumentDetails(id="example-water-report-2023", title_en=ENGLISH_REPORT_TITLE)

# The Arabic fixture documents. tests/fixtures/make_arabic_reports.py wrote
# both PDFs and says what is on which page. The first extracts well; the
# second has a page that extracts as garbage, one that extracts reversed,
# and a scanned one.
ARABIC_REPORT_PDF = Path(__file__).parent / "fixtures" / "arabic-report.pdf"
ARABIC_REPORT_TITLE = "هيئة النقل المثالية: التقرير السنوي لعام 2021"
ARABIC_REPORT = DocumentDetails(id="example-transport-report-2021", title_ar=ARABIC_REPORT_TITLE)
BROKEN_REPORT_PDF = Path(__file__).parent / "fixtures" / "broken-arabic-report.pdf"
BROKEN_REPORT = DocumentDetails(
    id="example-port-report-2021", title_ar="ميناء المدينة المثالية: التقرير السنوي لعام 2021"
)

# The fixture spreadsheet. tests/fixtures/make_spreadsheet.py wrote it and
# says what is on which sheet and row.
SPREADSHEET = Path(__file__).parent / "fixtures" / "regional-figures.xlsx"
SPREADSHEET_TITLE = "Example Water Authority: regional figures 2023"
REGIONAL_FIGURES = DocumentDetails(id="example-regional-figures-2023", title_en=SPREADSHEET_TITLE)
# Its tables' names in the extracted schema, which a query names: the
# document id and the sheet's place in the workbook.
SPENDING_TABLE = "example_regional_figures_2023_sheet_1"
CITIES_TABLE = "example_regional_figures_2023_sheet_2"

# The fixture PDF with ruled tables. tests/fixtures/make_tables_report.py
# wrote it and says what is on which page: an English table on page 3
# (printed "2") and an Arabic one on page 4 (printed "3").
TABLES_REPORT_PDF = Path(__file__).parent / "fixtures" / "tables-report.pdf"
TABLES_REPORT_TITLE = "Example Water Authority Treatment Report 2023"
TABLES_REPORT = DocumentDetails(id="example-treatment-report-2023", title_en=TABLES_REPORT_TITLE)
# Its tables' names in the extracted schema: the document id, the page and
# the table's place on it.
PLANTS_TABLE = "example_treatment_report_2023_page_3_table_1"
ARABIC_PLANTS_TABLE = "example_treatment_report_2023_page_4_table_1"

# The full-text configurations the settings name by default, for tests that
# call the chunk stage or the retrieval function themselves.
FULL_TEXT = FullTextConfigurations(arabic="arabic", english="english")

# The size of the embedding table's vectors.
DIMENSIONS = 1024


def page_row(document_id: str, number: int, text: str, label: str | None = None) -> Page:
    """A page as extraction stores one with usable text, for a test that puts rows in."""
    return Page(
        document_id=document_id,
        number=number,
        label=label,
        text=text,
        normalised_text=normalise(text),
        extraction_grade="usable",
    )


class HashingEmbedder:
    """
    A stand-in for the embedding model: each word of a text is hashed to one
    of the vector's dimensions. Texts that share words come out near each
    other, which is all the tests need, and the same text always gives the
    same vector, in every process.
    """

    def __init__(self, model: str = "test/hashing-embedder") -> None:
        self.model = model
        self.calls = 0
        # A real model says what it ran on; this one says nothing.
        self.device: str | None = None
        # The kind of each call, in order: what the caller said its texts were.
        self.kinds: list[EmbeddingKind] = []

    def embed(self, texts: Sequence[str], *, kind: EmbeddingKind) -> list[list[float]]:
        self.calls += 1
        self.kinds.append(kind)
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        # \w is any letter or digit, Arabic as much as Latin.
        for word in re.findall(r"\w+", text.casefold()):
            vector[zlib.crc32(word.encode()) % DIMENSIONS] += 1.0
        length = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / length for value in vector]


class OrderKeepingReranker:
    """
    A stand-in for the re-ranker with no opinion: the first text it is given
    scores highest, the last lowest. What comes back from retrieval is then
    what the two searches and their fusion put forward, in their order.
    """

    def __init__(self) -> None:
        # The question and the texts of each call, for a test that asks
        # what was re-ranked.
        self.questions: list[str] = []
        self.given: list[list[str]] = []

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        self.questions.append(question)
        self.given.append(list(texts))
        return [1 / position for position in range(1, len(texts) + 1)]


type Event = tuple[str, dict[str, Any]]


def parse_events(body: str) -> list[Event]:
    """A server-sent event stream as (event name, parsed data) pairs."""
    events: list[Event] = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        fields: dict[str, list[str]] = {}
        for line in block.split("\n"):
            # A line starting with a colon is a comment, such as a keep-alive.
            if line and not line.startswith(":"):
                name, _, value = line.partition(":")
                fields.setdefault(name, []).append(value.removeprefix(" "))
        if "data" in fields:
            events.append((fields["event"][0], json.loads("\n".join(fields["data"]))))
    return events


async def ask(client: AsyncClient, question: str, thread_id: str | None = None) -> list[Event]:
    """
    Ask a question and give back the events of the answer's stream: a
    follow-up in a conversation when `thread_id` is given.
    """
    body = (
        {"question": question}
        if thread_id is None
        else {"question": question, "thread_id": thread_id}
    )
    response = await client.post(QUESTIONS, json=body)

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return parse_events(response.text)


def named(events: list[Event], name: str) -> list[dict[str, Any]]:
    """The data of every event with this name, in order."""
    return [data for event, data in events if event == name]
