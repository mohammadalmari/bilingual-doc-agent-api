"""Small helpers and constants shared by the test modules."""

import json
import math
import re
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from httpx import AsyncClient

from app.ingestion.extract import DocumentDetails

# Written out rather than imported from the app: if a path changed by
# accident, the tests should notice.
HEALTH = "/health"
QUESTIONS = "/questions"

# Nothing listens on port 1, so connecting is refused at once.
UNREACHABLE_DATABASE_URL = "postgresql+psycopg://nobody@127.0.0.1:1/nowhere"

# The English fixture document. tests/fixtures/make_english_report.py wrote
# the PDF and says what is on which page.
ENGLISH_REPORT_PDF = Path(__file__).parent / "fixtures" / "english-report.pdf"
ENGLISH_REPORT_TITLE = "Example Water Authority Annual Report 2023"
ENGLISH_REPORT = DocumentDetails(id="example-water-report-2023", title_en=ENGLISH_REPORT_TITLE)

# The size of the embedding table's vectors.
DIMENSIONS = 1024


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

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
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


async def ask(client: AsyncClient, question: str) -> list[Event]:
    """Ask a question and give back the events of the answer's stream."""
    response = await client.post(QUESTIONS, json={"question": question})

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return parse_events(response.text)


def named(events: list[Event], name: str) -> list[dict[str, Any]]:
    """The data of every event with this name, in order."""
    return [data for event, data in events if event == name]
