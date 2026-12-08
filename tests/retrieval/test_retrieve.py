"""
The retrieval function, called as the answering function calls it: on the
ingested English fixture PDF and on documents put in as rows, against the
real database, with stand-ins for the embedding model and the re-ranker.

The stand-in re-ranker keeps the order it is given, so what comes back is
what the two searches and their fusion put forward. Scores are asserted only
where a test's own re-ranker fixes them, and order only at the top: both
change under tuning, and the eval harness measures them.
"""

from collections.abc import Sequence
from datetime import date

import pytest
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.chunk import chunk
from app.ingestion.text import FullTextConfigurations
from app.retrieval.service import DateRange, SearchLanguage, retrieve
from tests.conftest import MakeDocument
from tests.helpers import ENGLISH_REPORT_TITLE, FULL_TEXT, HashingEmbedder, OrderKeepingReranker

pytestmark = pytest.mark.anyio

# The most candidates the re-ranker may be given for one question. Written
# out rather than imported: if the limit grew by accident, the tests should
# notice, since every one of them is read in full by a slow model. Tuning
# it down needs no change here.
MOST_RERANKED = 30

# A question the stand-in embedding model finds near any text that has its
# words, and that full-text search matches to nothing: all three are stop
# words. What comes back for it came from vector search.
ONLY_VECTOR_SEARCH_MATCHES = "what about the"


@pytest.fixture
def unembedded() -> HashingEmbedder:
    """
    An embedding model nothing was embedded with: vector search finds
    nothing for it, so what comes back came from full-text search.
    """
    return HashingEmbedder(model="test/model-nothing-was-embedded-with")


# --- vector search ---


async def test_the_question_is_embedded_as_a_query_and_the_chunks_were_embedded_as_passages(
    db: AsyncSession, embedder: HashingEmbedder, reranker: OrderKeepingReranker, english_report: str
) -> None:
    """A model with prefixes (multilingual-e5) is told which of the two each text is."""
    assert set(embedder.kinds) == {"passage"}

    await retrieve(
        db, embedder, reranker, "kilometres of pipeline replaced", configurations=FULL_TEXT
    )

    assert embedder.kinds[-1] == "query"


async def test_the_best_passage_is_the_one_about_the_question_with_where_it_is_from(
    db: AsyncSession, embedder: HashingEmbedder, reranker: OrderKeepingReranker, english_report: str
) -> None:
    passages = await retrieve(
        db, embedder, reranker, "kilometres of pipeline replaced", configurations=FULL_TEXT
    )

    best = passages[0]
    assert "42 kilometres of pipeline" in best.text
    assert best.document_id == english_report
    assert (best.title_en, best.title_ar) == (ENGLISH_REPORT_TITLE, None)
    # The third sheet of the file, which the document numbers "1".
    assert (best.page_number, best.page_label) == (3, "1")


async def test_no_more_passages_come_back_than_asked_for(
    db: AsyncSession, embedder: HashingEmbedder, reranker: OrderKeepingReranker, english_report: str
) -> None:
    passages = await retrieve(
        db, embedder, reranker, "revenue in million dinars", configurations=FULL_TEXT, limit=2
    )

    assert len(passages) == 2
    assert len({passage.chunk_id for passage in passages}) == 2


async def test_only_embeddings_from_the_questions_own_model_are_searched(
    db: AsyncSession,
    embedder: HashingEmbedder,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    english_report: str,
) -> None:
    """Vectors from two models are not comparable, whatever their distance says."""
    with_its_own = await retrieve(
        db, embedder, reranker, ONLY_VECTOR_SEARCH_MATCHES, configurations=FULL_TEXT
    )
    with_another = await retrieve(
        db, unembedded, reranker, ONLY_VECTOR_SEARCH_MATCHES, configurations=FULL_TEXT
    )

    assert with_its_own != []
    assert with_another == []


async def test_an_empty_corpus_has_no_passages_and_nothing_to_re_rank(
    db: AsyncSession, embedder: HashingEmbedder, reranker: OrderKeepingReranker
) -> None:
    assert (
        await retrieve(
            db, embedder, reranker, "kilometres of pipeline replaced", configurations=FULL_TEXT
        )
        == []
    )
    assert reranker.given == []


# --- full-text search ---


async def test_full_text_search_finds_an_english_word_written_in_another_form(
    db: AsyncSession,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    english_report: str,
) -> None:
    """The English configuration: "dinar" is the word the report writes "dinars"."""
    passages = await retrieve(
        db, unembedded, reranker, "What about the dinar?", configurations=FULL_TEXT
    )

    assert [passage.page_number for passage in passages] == [5]
    assert "58.3 million dinars" in passages[0].text


async def test_full_text_search_finds_an_arabic_word_in_an_arabic_chunk(
    db: AsyncSession,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    make_document: MakeDocument,
) -> None:
    await make_document(
        "arabic",
        ["انخفض التسرب إلى ٢٧ بالمئة.", "استبدلت الهيئة ٤٢ كيلومتراً من الأنابيب القديمة."],
    )

    passages = await retrieve(
        db, unembedded, reranker, "كم كيلومتراً استبدلت الهيئة؟", configurations=FULL_TEXT
    )

    assert [passage.page_number for passage in passages] == [2]


@pytest.mark.parametrize(
    "question",
    [
        "what about the",  # only stop words: no term is left to search for
        "& | ! ( ) <-> :* '",  # what a full-text query is written in, as text
        "؟ ، ٪",  # only Arabic punctuation
        "ماذا عن هذا؟",  # only Arabic stop words, which the Arabic configuration keeps
        "\x00",  # the one character Postgres takes in no text at all
    ],
)
async def test_a_question_with_no_term_in_it_matches_nothing_and_is_not_an_error(
    db: AsyncSession,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    english_report: str,
    question: str,
) -> None:
    assert await retrieve(db, unembedded, reranker, question, configurations=FULL_TEXT) == []


async def test_a_question_is_searched_for_as_text_whatever_characters_it_has(
    db: AsyncSession,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    english_report: str,
) -> None:
    question = "dinars\x00 & !(nothing) | 'quoted' <-> :*"

    passages = await retrieve(db, unembedded, reranker, question, configurations=FULL_TEXT)

    assert [passage.page_number for passage in passages] == [5]


async def test_the_chunk_with_more_of_the_questions_terms_comes_before_chunks_repeating_fewer(
    db: AsyncSession,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    make_document: MakeDocument,
) -> None:
    """
    The exact term at the size where it matters: more chunks repeat two
    common words of the question, over and over, than a search puts
    forward, and one chunk has the circular's number, once.
    """
    await make_document(
        "reports",
        [f"Report {n}: " + "the report says it is late. " * 12 for n in range(100, 135)],
    )
    await make_document("circulars", ["Circular 17 amends the report on tariffs."])

    passages = await retrieve(
        db,
        unembedded,
        reranker,
        "What does the report say about circular 17?",
        configurations=FULL_TEXT,
    )

    assert passages[0].document_id == "circulars"


# --- full-text search in Arabic ---


@pytest.mark.parametrize(
    "question",
    [
        "شَغَّلَتِ الهيئةُ الحافلاتِ الكهربائيةَ",  # with every vowel mark
        "أنشأت إدارة الصيانة ورشاً",  # alef with hamza, where the text has none
        "متى انتهى العمل؟",  # alef maqsura, where the text writes ya
        "الهـــيئة",  # stretched with tatweel
    ],
)
async def test_an_arabic_question_finds_text_spelt_without_its_marks_and_letter_forms(
    db: AsyncSession,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    make_document: MakeDocument,
    question: str,
) -> None:
    await make_document("other", ["انخفض عدد الحوادث في المدينة."])
    await make_document(
        "plain",
        ["شغلت الهيئة الحافلات الكهربائية وانشات ادارة الصيانة ورشا حتي انتهي العمل."],
    )

    passages = await retrieve(db, unembedded, reranker, question, configurations=FULL_TEXT)

    assert [passage.document_id for passage in passages] == ["plain"]


async def test_arabic_digits_in_a_question_find_the_same_number_in_western_digits_and_back(
    db: AsyncSession,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    make_document: MakeDocument,
) -> None:
    await make_document("western", ["بلغ عدد الحافلات 315 حافلة."])
    await make_document("arabic", ["بلغ عدد الحوادث ١٢٧ حادثا."])

    by_arabic_digits = await retrieve(
        db, unembedded, reranker, "\u0663\u0661\u0665", configurations=FULL_TEXT
    )
    by_western_digits = await retrieve(db, unembedded, reranker, "127", configurations=FULL_TEXT)

    assert [passage.document_id for passage in by_arabic_digits] == ["western"]
    assert [passage.document_id for passage in by_western_digits] == ["arabic"]


async def test_an_arabic_word_finds_another_form_of_it_under_the_arabic_configuration_only(
    db: AsyncSession,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    make_document: MakeDocument,
) -> None:
    """
    "سائق" (a driver) and "السائقين" (the drivers) are one word to the
    Arabic stemmer. Under `simple`, the configuration it can be compared
    with, each is only itself. The chunks are indexed under each in turn,
    as the setting would have the chunk stage do.
    """
    simple = FullTextConfigurations(arabic="simple", english="simple")
    await make_document("drivers", ["تلقى جميع السائقين تدريبا."])

    stemmed = await retrieve(db, unembedded, reranker, "سائق", configurations=FULL_TEXT)
    await chunk(db, "drivers", configurations=simple)
    unstemmed = await retrieve(db, unembedded, reranker, "سائق", configurations=simple)
    exact = await retrieve(db, unembedded, reranker, "السائقين", configurations=simple)

    assert [passage.document_id for passage in stemmed] == ["drivers"]
    assert unstemmed == []
    assert [passage.document_id for passage in exact] == ["drivers"]


async def test_an_arabic_chunk_with_the_term_comes_before_chunks_repeating_stop_words(
    db: AsyncSession,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    make_document: MakeDocument,
) -> None:
    """
    Postgres's Arabic configuration keeps "في", "من" and "عن": without a
    list of its own, every one of them in a question would be a term, and
    more chunks have two of them than a search puts forward.
    """
    await make_document(
        "minutes",
        [f"محضر رقم {n}: " + "تحدث في الاجتماع عن من حضر وعن من غاب. " * 8 for n in range(35)],
    )
    await make_document("port", ["استقبل الميناء سفنا كثيرة."])

    passages = await retrieve(
        db, unembedded, reranker, "ماذا في التقرير عن الميناء من معلومات؟", configurations=FULL_TEXT
    )

    assert passages[0].document_id == "port"


# --- fusion ---


async def test_a_chunk_both_searches_find_comes_before_a_nearer_one_only_vector_search_finds(
    db: AsyncSession,
    embedder: HashingEmbedder,
    reranker: OrderKeepingReranker,
    make_document: MakeDocument,
) -> None:
    await make_document(
        "notes",
        [
            # Nothing but the question's own words, in the form it uses: the
            # nearest text there could be, with no term full text matches.
            "What about the? What about the?",
            "The meter readings for March were late.",
            "Leakage fell.",
        ],
    )

    passages = await retrieve(
        db, embedder, reranker, "What about the meters?", configurations=FULL_TEXT
    )

    assert [passage.page_number for passage in passages][:2] == [2, 1]


# --- re-ranking ---


class PhraseReranker:
    """Thinks a text relevant when it has one phrase, whatever the question."""

    def __init__(self, phrase: str) -> None:
        self.phrase = phrase

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        return [0.9 if self.phrase in text else 0.2 for text in texts]


async def test_passages_come_back_in_the_re_rankers_order_each_with_its_score(
    db: AsyncSession, embedder: HashingEmbedder, english_report: str
) -> None:
    # Both searches put the pipeline page first for this question. The
    # re-ranker prefers the revenue page, and its word is the last one.
    reranker = PhraseReranker("58.3 million dinars")

    passages = await retrieve(
        db, embedder, reranker, "kilometres of pipeline replaced", configurations=FULL_TEXT
    )

    assert "58.3 million dinars" in passages[0].text
    assert len(passages) > 1
    assert [passage.score for passage in passages] == [0.9] + [0.2] * (len(passages) - 1)


async def test_no_transaction_is_open_while_the_re_ranker_reads(
    db: AsyncSession, embedder: HashingEmbedder, english_report: str
) -> None:
    """
    An open transaction is a connection kept from the pool, and the
    re-ranker takes a second or more: a few questions at once would leave
    none for the next request.
    """

    class Watching:
        open_while_scoring: bool | None = None

        async def score(self, question: str, texts: Sequence[str]) -> list[float]:
            self.open_while_scoring = db.in_transaction()
            return [0.5] * len(texts)

    watching = Watching()

    passages = await retrieve(
        db, embedder, watching, "kilometres of pipeline replaced", configurations=FULL_TEXT
    )

    assert passages != []
    assert watching.open_while_scoring is False


async def test_the_re_ranker_reads_the_question_and_only_the_best_merged_candidates(
    db: AsyncSession,
    embedder: HashingEmbedder,
    reranker: OrderKeepingReranker,
    make_document: MakeDocument,
) -> None:
    # Two documents the searches disagree on, each with more pages than a
    # search puts forward: vector search finds the first nearest, full-text
    # search matches only the second. Merged, they are twice what may be
    # re-ranked.
    await make_document("near", [f"What about the item {n}? What about the." for n in range(35)])
    await make_document("matching", [f"Pipeline section {n} was replaced." for n in range(35)])

    passages = await retrieve(
        db, embedder, reranker, "What about the pipelines?", configurations=FULL_TEXT
    )

    [given] = reranker.given
    assert reranker.questions == ["What about the pipelines?"]
    assert len(given) <= MOST_RERANKED
    assert any("item" in text for text in given)
    assert any("Pipeline" in text for text in given)
    assert {passage.text for passage in passages} <= set(given)


# --- the filters ---


async def test_a_document_filter_keeps_every_other_document_out_of_both_searches(
    db: AsyncSession,
    embedder: HashingEmbedder,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    make_document: MakeDocument,
) -> None:
    for id_ in ("first", "second", "third"):
        await make_document(id_, ["The authority replaced 42 kilometres of pipeline."])

    # Once through each search alone, then through both.
    by_vector = await retrieve(
        db,
        embedder,
        reranker,
        ONLY_VECTOR_SEARCH_MATCHES,
        configurations=FULL_TEXT,
        document_ids=["second"],
    )
    by_full_text = await retrieve(
        db,
        unembedded,
        reranker,
        "pipelines",
        configurations=FULL_TEXT,
        document_ids=["second", "third"],
    )
    by_both = await retrieve(
        db, embedder, reranker, "the pipelines", configurations=FULL_TEXT, document_ids=["third"]
    )

    assert {passage.document_id for passage in by_vector} == {"second"}
    assert {passage.document_id for passage in by_full_text} == {"second", "third"}
    assert {passage.document_id for passage in by_both} == {"third"}


async def test_one_document_id_given_as_a_string_is_refused_not_read_letter_by_letter(
    db: AsyncSession, embedder: HashingEmbedder, reranker: OrderKeepingReranker, english_report: str
) -> None:
    """
    A string is a collection of strings, its characters, so the mistake
    type-checks. Read that way it matches no document, and the caller gets
    what an honest "nothing found" looks like.
    """
    with pytest.raises(TypeError, match="document_ids"):
        await retrieve(
            db,
            embedder,
            reranker,
            "the pipeline replaced",
            configurations=FULL_TEXT,
            document_ids=english_report,
        )


async def test_an_empty_document_filter_lets_nothing_through(
    db: AsyncSession, embedder: HashingEmbedder, reranker: OrderKeepingReranker, english_report: str
) -> None:
    """Not the same as no filter: a caller allowed no documents gets none."""
    passages = await retrieve(
        db, embedder, reranker, "the pipeline replaced", configurations=FULL_TEXT, document_ids=[]
    )

    assert passages == []


@pytest.mark.parametrize(
    ("date_range", "expected"),
    [
        (DateRange(date(2023, 1, 1), date(2023, 12, 31)), {"from-2023"}),
        (DateRange(start=date(2022, 1, 1)), {"from-2023"}),  # no end
        (DateRange(end=date(2022, 1, 1)), {"from-2021"}),  # no start
        # Both ends are days a document was published on, and both are in.
        (DateRange(date(2021, 6, 30), date(2023, 3, 1)), {"from-2021", "from-2023"}),
        (DateRange(date(2024, 1, 1), date(2024, 12, 31)), set()),
        (None, {"from-2021", "from-2023", "undated"}),
    ],
)
async def test_a_date_range_keeps_only_documents_published_within_it_in_both_searches(
    db: AsyncSession,
    embedder: HashingEmbedder,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    make_document: MakeDocument,
    date_range: DateRange | None,
    expected: set[str],
) -> None:
    """A document with no publication date cannot be shown to be in a range."""
    text = "The authority replaced 42 kilometres of pipeline."
    await make_document("from-2021", [text], publication_date=date(2021, 6, 30))
    await make_document("from-2023", [text], publication_date=date(2023, 3, 1))
    await make_document("undated", [text])

    by_vector = await retrieve(
        db,
        embedder,
        reranker,
        ONLY_VECTOR_SEARCH_MATCHES,
        configurations=FULL_TEXT,
        date_range=date_range,
    )
    by_full_text = await retrieve(
        db, unembedded, reranker, "pipelines", configurations=FULL_TEXT, date_range=date_range
    )

    assert {passage.document_id for passage in by_vector} == expected
    assert {passage.document_id for passage in by_full_text} == expected


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        pytest.param("ar", {"arabic", "mixed"}, id="arabic"),
        pytest.param("en", {"english", "mixed"}, id="english"),
        pytest.param(None, {"arabic", "english", "mixed"}, id="any"),
    ],
)
async def test_a_language_keeps_only_chunks_in_it_and_mixed_ones_in_both_searches(
    db: AsyncSession,
    embedder: HashingEmbedder,
    unembedded: HashingEmbedder,
    reranker: OrderKeepingReranker,
    make_document: MakeDocument,
    language: SearchLanguage | None,
    expected: set[str],
) -> None:
    """Each text has the word pipeline, so that full-text search finds all three."""
    await make_document(
        "arabic", ["استبدلت الهيئة اثنين وأربعين كيلومترا من الأنابيب القديمة في المدينة pipeline"]
    )
    await make_document("english", ["The authority replaced 42 kilometres of old pipeline."])
    await make_document("mixed", ["Pipeline الأنابيب replaced استبدلت"])

    by_vector = await retrieve(
        db,
        embedder,
        reranker,
        ONLY_VECTOR_SEARCH_MATCHES,
        configurations=FULL_TEXT,
        language=language,
    )
    by_full_text = await retrieve(
        db, unembedded, reranker, "pipelines", configurations=FULL_TEXT, language=language
    )

    assert {passage.document_id for passage in by_vector} == expected
    assert {passage.document_id for passage in by_full_text} == expected
