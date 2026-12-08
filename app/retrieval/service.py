"""
The retrieval function: a question in, the passages that best answer it out.

This is the only path from a question to chunks. Everything that answers
goes through it, so its filters (documents, a date range) hold everywhere.

Three steps. Two searches, the legs, each give a ranked list of chunks:
vector search, with the question embedded by the same model as the chunks,
and Postgres full-text search, which finds the exact term (a circular's
number, a name) that an embedding blurs. The lists are merged by reciprocal
rank fusion. The best of the merged list are then scored against the
question by the re-ranker, and its order is the one returned.
"""

import math
from collections.abc import Collection
from dataclasses import dataclass
from datetime import date
from typing import Literal

from asyncer import asyncify
from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, text
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.tracing import step
from app.ingestion.embedder import Embedder
from app.ingestion.models import EMBEDDING_DIMENSIONS
from app.ingestion.text import FullTextConfigurations, normalise, split_scripts
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker

# How many passages a question gets. Also what bounds the prompt's size.
PASSAGE_LIMIT = 8

# How many chunks each leg may put forward, and how many of the merged list
# the re-ranker reads. The second is what a question costs: the re-ranker
# reads every candidate in full. Neither number is tuned.
LEG_LIMIT = 30
CANDIDATE_LIMIT = 30

# In both legs the filters are written the same way. A filter that is not
# asked for arrives as NULL and lets every row through. A document with no
# publication date is in no range: it cannot be shown to belong.

# Ordered by the distance operator itself, with the model as a plain equality,
# which is the shape the per-model index (see the migrations) can serve.
_NEAREST = text(
    """
    SELECT chunk.id
    FROM embedding
    JOIN chunk ON chunk.id = embedding.chunk_id
    LEFT JOIN page ON page.id = chunk.page_id
    LEFT JOIN sheet ON sheet.id = chunk.sheet_id
    JOIN document ON document.id = coalesce(page.document_id, sheet.document_id)
    WHERE embedding.model = :model
      AND (CAST(:document_ids AS text[]) IS NULL
           OR document.id = ANY(CAST(:document_ids AS text[])))
      AND (CAST(:published_from AS date) IS NULL
           OR document.publication_date >= CAST(:published_from AS date))
      AND (CAST(:published_to AS date) IS NULL
           OR document.publication_date <= CAST(:published_to AS date))
      AND (CAST(:language AS text) IS NULL
           OR chunk.language IN (CAST(:language AS text), 'mixed'))
    ORDER BY embedding.vector <=> CAST(:question AS vector)
    LIMIT :limit
    """
).bindparams(bindparam("question", type_=Vector(EMBEDDING_DIMENSIONS)))

# A chunk matches when it has any of the question's terms, not all of them:
# a question is a sentence, and no chunk repeats it word for word. Postgres
# parses the question (plainto_tsquery takes any text and gives terms joined
# by AND) and the ANDs are then turned into ORs.
#
# The question comes in two parts, as chunks were indexed: its Arabic words,
# parsed under the Arabic configuration, and the rest under the English one.
# The two queries are joined by OR, and the terms of both are counted.
#
# The chunk with the most different terms of the question comes first, and
# Postgres's own rank only orders chunks that have as many. On its own a
# rank rewards repetition: chunks that say "report" and "says" over and over
# came before the one chunk with "circular 17".
_MATCHING = text(
    """
    WITH question AS (
        SELECT CAST(
            replace(
                CAST(plainto_tsquery(CAST(:arabic_configuration AS regconfig), :arabic)
                     AS text),
                ' & ', ' | '
            ) AS tsquery
        ) || CAST(
            replace(
                CAST(plainto_tsquery(CAST(:english_configuration AS regconfig), :other)
                     AS text),
                ' & ', ' | '
            ) AS tsquery
        ) AS terms,
        tsvector_to_array(
            to_tsvector(CAST(:arabic_configuration AS regconfig), :arabic)
            || to_tsvector(CAST(:english_configuration AS regconfig), :other)
        ) AS lexemes
    )
    SELECT chunk.id
    FROM question
    JOIN chunk ON chunk.search_vector @@ question.terms
    LEFT JOIN page ON page.id = chunk.page_id
    LEFT JOIN sheet ON sheet.id = chunk.sheet_id
    JOIN document ON document.id = coalesce(page.document_id, sheet.document_id)
    WHERE (CAST(:document_ids AS text[]) IS NULL
           OR document.id = ANY(CAST(:document_ids AS text[])))
      AND (CAST(:published_from AS date) IS NULL
           OR document.publication_date >= CAST(:published_from AS date))
      AND (CAST(:published_to AS date) IS NULL
           OR document.publication_date <= CAST(:published_to AS date))
      AND (CAST(:language AS text) IS NULL
           OR chunk.language IN (CAST(:language AS text), 'mixed'))
    ORDER BY cardinality(ARRAY(
                 SELECT unnest(question.lexemes)
                 INTERSECT
                 SELECT unnest(tsvector_to_array(chunk.search_vector))
             )) DESC,
             ts_rank(chunk.search_vector, question.terms) DESC,
             chunk.id
    LIMIT :limit
    """
)

# Arabic words, normalised, that say nothing of what a question is about.
# Postgres's Arabic configuration has no stop-word list, so without these
# every "في" and "من" of a question would be a term, and a chunk would count
# as matching the question for having them. Only the question's are taken
# out: a chunk's are terms no question has.
ARABIC_STOP_WORDS = frozenset(
    {
        "و", "ف", "ب", "ل", "ك",
        "في", "من", "الي", "علي", "عن", "مع", "حتي", "منذ", "عند", "لدي",
        "بين", "بعد", "قبل", "خلال", "حول", "ضد", "نحو",
        "ان", "او", "ام", "ثم", "بل", "لكن", "اذا", "لو", "قد", "لقد",
        "لا", "لم", "لن", "ما", "ماذا", "هل", "كم", "كيف", "متي", "اين", "لماذا", "اي",
        "هذا", "هذه", "ذلك", "تلك", "هناك", "هنا",
        "الذي", "التي", "الذين", "اللذين", "اللتين", "اللواتي",
        "هو", "هي", "هم", "هن", "هما", "انا", "نحن", "انت", "انتم",
        "كان", "كانت", "كانوا", "يكون", "تكون",
        "كل", "بعض", "غير", "اكثر", "اقل", "جدا", "ايضا", "فقط",
    }
)  # fmt: skip


def search_terms(question: str) -> tuple[str, str]:
    """
    A question as full-text search parses it: normalised as chunks are,
    then split into its Arabic words, less the stop words, and the rest.
    """
    arabic, other = split_scripts(normalise(question))
    words = [word for word in arabic.split() if word not in ARABIC_STOP_WORDS]
    return " ".join(words), other


_PASSAGES = text(
    """
    SELECT chunk.id, chunk.text, document.id, document.title_en, document.title_ar,
           page.number, page.label, sheet.name, extracted_table.first_row,
           extracted_table.last_row, extracted_table.id
    FROM chunk
    LEFT JOIN page ON page.id = chunk.page_id
    LEFT JOIN sheet ON sheet.id = chunk.sheet_id
    JOIN document ON document.id = coalesce(page.document_id, sheet.document_id)
    LEFT JOIN extracted_table ON extracted_table.id = chunk.table_id
    WHERE chunk.id = ANY(:chunk_ids)
    """
)


# A chunk's language as the chunk stage tags it, less `mixed`: a filter for
# one language keeps the mixed chunks too, which have words of both.
type SearchLanguage = Literal["ar", "en"]


@dataclass(frozen=True)
class DateRange:
    """
    Publication dates, both ends included. An end left as None is open.
    """

    start: date | None = None
    end: date | None = None


@dataclass(frozen=True)
class PageLocation:
    """Where a passage of a PDF is: the physical page, from 1, and what the document calls it."""

    number: int
    label: str | None


@dataclass(frozen=True)
class SheetLocation:
    """Where a passage of a spreadsheet is: a sheet, and its rows, both ends included."""

    sheet: str
    first_row: int
    last_row: int


@dataclass(frozen=True)
class Passage:
    """A chunk as found for one question, with where it is from."""

    chunk_id: int
    text: str
    document_id: str
    title_en: str | None
    title_ar: str | None
    location: PageLocation | SheetLocation
    # What the re-ranker gave the passage for this question: higher is more
    # relevant. The scale is the re-ranker's own; bge-reranker-v2-m3 gives a
    # number between 0 and 1.
    score: float
    # The extracted table the passage describes, for a table's chunk.
    table_id: int | None = None

    @property
    def page_number(self) -> int | None:
        return self.location.number if isinstance(self.location, PageLocation) else None

    @property
    def page_label(self) -> str | None:
        return self.location.label if isinstance(self.location, PageLocation) else None


async def retrieve(
    session: AsyncSession,
    embedder: Embedder,
    reranker: Reranker,
    question: str,
    *,
    configurations: FullTextConfigurations,
    date_range: DateRange | None = None,
    document_ids: Collection[str] | None = None,
    language: SearchLanguage | None = None,
    limit: int = PASSAGE_LIMIT,
) -> list[Passage]:
    """
    The `limit` passages that best answer the question, best first.

    `configurations` are the full-text configurations the chunks were
    indexed under, which the settings name. `date_range` keeps only
    documents published within it, `document_ids` only those documents, and
    `language` only chunks in that language or mixed. An empty
    `document_ids` is a filter no document passes, not the absence of one.

    Only reads, and ends the session's transaction once it has read, before
    the re-ranker starts: the connection must not wait out a model. It ends
    it by rolling back, so commit what the session has written before
    calling this, and read again any object loaded through the session
    before it: a rollback expires them.
    """
    if isinstance(document_ids, str):
        # A string is a collection of strings, its characters, and those
        # match no document: the caller would take a mistake for "nothing
        # found".
        raise TypeError("document_ids takes a collection of document ids, not one id as a string")
    scope = {
        "document_ids": None if document_ids is None else list(document_ids),
        "published_from": None if date_range is None else date_range.start,
        "published_to": None if date_range is None else date_range.end,
        "language": language,
    }
    # Both searches and their merge; the re-ranking after them is a step
    # of its own.
    with step("retrieval", "retriever"):
        # The model blocks for as long as it computes.
        [vector] = await asyncify(embedder.embed)([question], kind="query")
        connection = await session.connection()
        nearest = await connection.scalars(
            _NEAREST, {"question": vector, "model": embedder.model, "limit": LEG_LIMIT, **scope}
        )
        # Postgres cannot store the NUL character, nor take it in a query.
        arabic, other = search_terms(question.replace("\x00", " "))
        matching = await connection.scalars(
            _MATCHING,
            {
                "arabic": arabic,
                "other": other,
                "arabic_configuration": configurations.arabic,
                "english_configuration": configurations.english,
                "limit": LEG_LIMIT,
                **scope,
            },
        )
        candidates = reciprocal_rank_fusion([nearest.all(), matching.all()])[:CANDIDATE_LIMIT]
        found = {
            row[0]: row for row in await connection.execute(_PASSAGES, {"chunk_ids": candidates})
        }
        # In the merged order, which is the order the re-ranker's ties keep. A
        # chunk deleted since the searches ran is no longer a candidate.
        chosen = [found[chunk_id] for chunk_id in candidates if chunk_id in found]
    await session.rollback()
    if not chosen:
        return []

    with step("re-ranking"):
        scores = await reranker.score(question, [row[1] for row in chosen])
    passages = [
        Passage(
            chunk_id=row[0],
            text=row[1],
            document_id=row[2],
            title_en=row[3],
            title_ar=row[4],
            location=(
                PageLocation(number=row[5], label=row[6])
                if row[7] is None
                else SheetLocation(sheet=row[7], first_row=row[8], last_row=row[9])
            ),
            score=float(score),
            table_id=row[10],
        )
        for row, score in zip(chosen, scores, strict=True)
    ]
    passages.sort(key=lambda passage: passage.score, reverse=True)
    return passages[:limit]


# Every chunk of one document, in reading order: a PDF's by page and place
# on it, a spreadsheet's by sheet.
_DOCUMENT_CHUNKS = text(
    """
    SELECT chunk.id, chunk.text, document.id, document.title_en, document.title_ar,
           page.number, page.label, sheet.name, extracted_table.first_row,
           extracted_table.last_row, extracted_table.id
    FROM chunk
    LEFT JOIN page ON page.id = chunk.page_id
    LEFT JOIN sheet ON sheet.id = chunk.sheet_id
    JOIN document ON document.id = coalesce(page.document_id, sheet.document_id)
    LEFT JOIN extracted_table ON extracted_table.id = chunk.table_id
    WHERE document.id = :document_id
    ORDER BY page.number, sheet.position, chunk.start_offset, chunk.id
    """
)


async def document_passages(session: AsyncSession, document_id: str) -> list[Passage]:
    """
    Every chunk of one document, in reading order, as passages: what a
    summary of the whole document is written from. Empty for a document
    that is not in the corpus (unknown, or kept out by its extraction
    grade, which leaves it no chunks).

    The other path to chunks besides `retrieve`, and the only one that is
    not a search: kept here so that a filter on what may be read is added
    to both. Ends the session's transaction, as `retrieve` does.

    Each passage's score is infinite: it was not found by a question, but
    chosen whole, and is above any threshold.
    """
    connection = await session.connection()
    rows = (await connection.execute(_DOCUMENT_CHUNKS, {"document_id": document_id})).all()
    await session.rollback()
    return [
        Passage(
            chunk_id=row[0],
            text=row[1],
            document_id=row[2],
            title_en=row[3],
            title_ar=row[4],
            location=(
                PageLocation(number=row[5], label=row[6])
                if row[7] is None
                else SheetLocation(sheet=row[7], first_row=row[8], last_row=row[9])
            ),
            score=math.inf,
            table_id=row[10],
        )
        for row in rows
    ]
