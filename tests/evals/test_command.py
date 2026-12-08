"""
The eval command, `python -m app.evals run`, as the maintainer runs it:
against the real database with the fixture reports ingested, the answering
function the API uses, and a dataset, manifest and price table the test
writes. The chat model, the judge, the embedder and the re-ranker are
stand-ins.
"""

from collections.abc import Sequence
from typing import Any, override

import pytest
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.chunk import chunk
from app.ingestion.embed import embed
from app.ingestion.text import FullTextConfigurations
from tests.answering.conftest import Say
from tests.evals.conftest import (
    ARABIC_ITEM,
    ARABIC_REVENUE,
    ARABIC_REVENUE_QUESTION,
    COST_OF_ONE_CALL,
    PIPELINE,
    PIPELINE_ITEM,
    PIPELINE_QUESTION,
    REFUSAL_ITEM,
    REFUSAL_QUESTION,
    REVENUE,
    ByQuestionChatModel,
    Evaluate,
    LowReranker,
    ScriptedJudgeModel,
    item,
)
from tests.helpers import ENGLISH_REPORT, HashingEmbedder, OrderKeepingReranker

pytestmark = pytest.mark.anyio

SIMPLE = FullTextConfigurations(arabic="simple", english="simple")


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    # The embedding model the fixture reports are embedded with, so that a
    # run that names none uses it.
    return {"embedding_model": "test/hashing-embedder"}


# --- what a run reports ---


async def test_a_run_writes_each_items_scores_to_a_file_in_the_dataset_order(
    evaluate: Evaluate, english_report: str, arabic_report: str
) -> None:
    outcome = await evaluate(
        [PIPELINE_ITEM, ARABIC_ITEM, REFUSAL_ITEM],
        replies={
            PIPELINE_QUESTION: [PIPELINE],
            ARABIC_REVENUE_QUESTION: [ARABIC_REVENUE],
            REFUSAL_QUESTION: None,
        },
    )

    assert outcome.status == 0, outcome.stderr
    assert outcome.report is not None
    assert outcome.report.format == 1
    pipeline, arabic, refusal = outcome.report.items
    assert [pipeline.id, arabic.id, refusal.id] == ["pipeline", "arabic-revenue", "dams"]
    for answered in (pipeline, arabic):
        assert answered.refused is False
        assert answered.error is None
        assert answered.scores.answer_correctness == 1.0
        assert answered.scores.citation_recall == 1.0
        assert answered.scores.citation_precision == 1.0
        assert answered.scores.support == 1.0
        assert answered.scores.retrieval_recall_at_k == 1.0
        assert answered.scores.refusal_correct is True
    assert [place.model_dump() for place in pipeline.cited] == [
        {"document": english_report, "page": 3}
    ]
    assert [place.model_dump() for place in arabic.cited] == [
        {"document": arabic_report, "page": 4}
    ]
    assert arabic.answer == ARABIC_REVENUE.text
    assert refusal.refused is True
    assert refusal.scores.refusal_correct is True


async def test_refusal_items_count_only_toward_refusal_accuracy(
    evaluate: Evaluate, english_report: str
) -> None:
    # The refusal item is answered instead, with a citation: that is wrong,
    # and must show only in refusal accuracy.
    outcome = await evaluate(
        [PIPELINE_ITEM, REFUSAL_ITEM],
        replies={PIPELINE_QUESTION: [PIPELINE], REFUSAL_QUESTION: [REVENUE]},
    )

    assert outcome.report is not None
    refusal = outcome.report.items[1]
    assert refusal.refused is False
    assert refusal.scores.model_dump() == {
        "answer_correctness": None,
        "citation_recall": None,
        "citation_precision": None,
        "support": None,
        "retrieval_recall_at_k": None,
        "refusal_correct": False,
    }
    summary = outcome.report.summary
    assert summary.answer_correctness == 1.0
    assert summary.citation_recall == 1.0
    assert summary.citation_precision == 1.0
    assert summary.support == 1.0
    assert summary.retrieval_recall_at_k == 1.0
    assert summary.refusal_accuracy == 0.5
    assert summary.refusal_items_refused == 0


async def test_an_answerable_item_that_is_refused_scores_zero_without_asking_the_judge(
    evaluate: Evaluate, english_report: str, judge: ScriptedJudgeModel
) -> None:
    outcome = await evaluate([PIPELINE_ITEM], replies={PIPELINE_QUESTION: None})

    assert outcome.report is not None
    [refused] = outcome.report.items
    assert refused.refused is True
    assert refused.scores.answer_correctness == 0.0
    assert refused.scores.citation_recall == 0.0
    assert refused.scores.citation_precision is None
    assert refused.scores.refusal_correct is False
    assert outcome.report.summary.answerable_items_refused == 1
    assert judge.prompts == []


async def test_a_citation_of_a_page_that_was_not_expected_lowers_recall_and_precision(
    evaluate: Evaluate, english_report: str, judge: ScriptedJudgeModel
) -> None:
    judge.correctness = "incorrect"

    outcome = await evaluate([PIPELINE_ITEM], replies={PIPELINE_QUESTION: [REVENUE]})

    assert outcome.report is not None
    [answered] = outcome.report.items
    assert [place.model_dump() for place in answered.cited] == [
        {"document": english_report, "page": 5}
    ]
    assert answered.scores.answer_correctness == 0.0
    assert answered.scores.citation_recall == 0.0
    assert answered.scores.citation_precision == 0.0


async def test_an_item_answered_from_a_sheet_is_scored_by_the_sheet_it_cites(
    evaluate: Evaluate, regional_figures: str, judge: ScriptedJudgeModel
) -> None:
    question = "How many customers does the West region have?"
    sheet_item = (
        "[[item]]\n"
        'id = "west-customers"\n'
        f'question = "{question}"\n'
        'expected_answer = "21,300."\n'
        f'expected_sources = [[{{ document = "{regional_figures}", sheet = "Spending" }}]]\n'
        'language = "en"\n'
        'type = "number"\n'
    )
    model = ByQuestionChatModel(
        replies={question: [Say("The West region has 21,300 customers.", citing=("21300",))]},
        sql="SELECT region, customers FROM example_regional_figures_2023_sheet_1 "
        "WHERE region = 'West'",
    )

    outcome = await evaluate([sheet_item], chat_model=model)

    assert outcome.report is not None
    [answered] = outcome.report.items
    assert [place.model_dump() for place in answered.cited] == [
        {"document": regional_figures, "sheet": "Spending"}
    ]
    assert answered.scores.citation_recall == 1.0
    assert answered.scores.citation_precision == 1.0
    assert answered.scores.retrieval_recall_at_k == 1.0
    # The judge is shown what the query returned, the figure included.
    assert answered.scores.support == 1.0
    assert any("21300" in prompt for prompt in judge.prompts if "<passage>" in prompt)


async def test_the_support_check_of_a_sheet_citation_is_shown_every_cited_row(
    evaluate: Evaluate, regional_figures: str, judge: ScriptedJudgeModel
) -> None:
    """West is the fourth row returned: past what a citation's snippet holds."""
    question = "How many customers does the West region have?"
    sheet_item = (
        "[[item]]\n"
        'id = "west-customers"\n'
        f'question = "{question}"\n'
        'expected_answer = "21,300."\n'
        f'expected_sources = [[{{ document = "{regional_figures}", sheet = "Spending" }}]]\n'
        'language = "en"\n'
        'type = "number"\n'
    )
    model = ByQuestionChatModel(
        replies={question: [Say("The West region has 21,300 customers.", citing=("21300",))]},
        sql="SELECT region, customers FROM example_regional_figures_2023_sheet_1 "
        "WHERE customers > 5000 ORDER BY source_row",
    )

    await evaluate([sheet_item], chat_model=model)

    support = [prompt for prompt in judge.prompts if "<passage>" in prompt]
    assert any("8 | West | 15.5 | 21300 | 2024-01-16" in prompt for prompt in support)


async def test_the_support_check_judges_each_cited_sentence_against_its_whole_passage(
    evaluate: Evaluate, english_report: str, judge: ScriptedJudgeModel
) -> None:
    judge.unsupported = ("58.3 million dinars",)

    outcome = await evaluate([PIPELINE_ITEM], replies={PIPELINE_QUESTION: [PIPELINE, REVENUE]})

    assert outcome.report is not None
    assert outcome.report.items[0].scores.support == 0.5
    assert judge.asked("support") == 2
    # The whole passage, not the citation's snippet of it: this sentence is
    # past the first 200 characters of page 3's text.
    assert any("median time to restore supply" in prompt for prompt in judge.prompts)


async def test_an_unchanged_answer_is_not_judged_again(
    evaluate: Evaluate, english_report: str, judge: ScriptedJudgeModel
) -> None:
    first = await evaluate([PIPELINE_ITEM], replies={PIPELINE_QUESTION: [PIPELINE]})
    asked_by_first = len(judge.prompts)
    second = await evaluate([PIPELINE_ITEM], replies={PIPELINE_QUESTION: [PIPELINE]})
    asked_by_second = len(judge.prompts) - asked_by_first
    reworded = Say(
        "In 2023 the authority replaced 42 kilometres of pipeline.", citing=("42 kilometres",)
    )
    await evaluate([PIPELINE_ITEM], replies={PIPELINE_QUESTION: [reworded]})

    assert first.report is not None
    assert second.report is not None
    assert asked_by_first == 2
    assert asked_by_second == 0
    assert second.report.items[0].scores == first.report.items[0].scores
    assert judge.asked("correctness") == 2
    assert judge.asked("support") == 2


# --- latency, tokens and cost ---


async def test_tokens_and_cost_come_from_the_answer_and_the_price_table(
    evaluate: Evaluate, english_report: str
) -> None:
    outcome = await evaluate([PIPELINE_ITEM], replies={PIPELINE_QUESTION: [PIPELINE]})

    assert outcome.report is not None
    [answered] = outcome.report.items
    assert (answered.input_tokens, answered.output_tokens) == (120, 30)
    assert answered.cost_usd == pytest.approx(COST_OF_ONE_CALL)
    assert answered.latency_seconds > 0
    summary = outcome.report.summary
    assert summary.cost_per_question_usd == pytest.approx(COST_OF_ONE_CALL)
    assert summary.latency_p50_seconds == pytest.approx(answered.latency_seconds)
    assert summary.latency_p95_seconds == pytest.approx(answered.latency_seconds)


async def test_a_question_refused_before_the_model_is_asked_costs_nothing(
    evaluate: Evaluate, english_report: str
) -> None:
    chat_model = ByQuestionChatModel()

    outcome = await evaluate([REFUSAL_ITEM], chat_model=chat_model, reranker=LowReranker())

    assert outcome.report is not None
    [refused] = outcome.report.items
    assert refused.refused is True
    assert (refused.input_tokens, refused.output_tokens, refused.cost_usd) == (0, 0, 0.0)
    assert chat_model.prompts == []


async def test_a_model_that_reports_no_token_counts_leaves_the_cost_unknown(
    evaluate: Evaluate, english_report: str
) -> None:
    chat_model = ByQuestionChatModel(replies={PIPELINE_QUESTION: [PIPELINE]}, reports=False)

    outcome = await evaluate([PIPELINE_ITEM], chat_model=chat_model)

    assert outcome.report is not None
    [answered] = outcome.report.items
    assert (answered.input_tokens, answered.output_tokens, answered.cost_usd) == (None, None, None)
    assert outcome.report.summary.cost_per_question_usd is None


# --- the run's parameters ---


async def test_the_models_and_full_text_configurations_are_chosen_for_one_run(
    evaluate: Evaluate, english_report: str, db: AsyncSession
) -> None:
    # The report indexed under `simple` and embedded with a second model as
    # well: what a run that chooses them needs to have been done first.
    await chunk(db, configurations=SIMPLE)
    await embed(db, HashingEmbedder("other/model"))

    outcome = await evaluate(
        [PIPELINE_ITEM],
        replies={PIPELINE_QUESTION: [PIPELINE]},
        arguments=[
            *("--chat-model", "scripted-model"),
            *("--embedding-model", "other/model"),
            *("--full-text-arabic", "simple"),
            *("--full-text-english", "simple"),
            *("--k", "3"),
        ],
    )

    assert outcome.status == 0, outcome.stderr
    assert outcome.report is not None
    parameters = outcome.report.parameters
    assert parameters.chat_model == "scripted-model"
    assert parameters.embedding_model == "other/model"
    assert parameters.full_text_configuration_arabic == "simple"
    assert parameters.full_text_configuration_english == "simple"
    assert parameters.retrieval_k == 3
    assert len(outcome.report.items[0].retrieved) <= 3


@pytest.mark.parametrize("mode", ["tools", "router"])
async def test_a_run_asks_the_agent_in_the_mode_chosen_and_records_it(
    evaluate: Evaluate, english_report: str, mode: str
) -> None:
    outcome = await evaluate(
        [PIPELINE_ITEM],
        replies={PIPELINE_QUESTION: [PIPELINE]},
        arguments=["--agent-mode", mode],
    )

    assert outcome.status == 0, outcome.stderr
    assert outcome.report is not None
    assert outcome.report.parameters.agent_mode == mode
    [result] = outcome.report.items
    assert result.scores.citation_recall == 1.0
    # With free tool choice the model is asked twice before the answer: a
    # search, then nothing more.
    calls = 3 if mode == "tools" else 1
    assert result.input_tokens == calls * 120


async def test_an_answer_only_run_asks_the_model_for_the_answer_alone_and_records_it(
    evaluate: Evaluate, english_report: str
) -> None:
    model = ByQuestionChatModel(replies={PIPELINE_QUESTION: [PIPELINE]})

    outcome = await evaluate([PIPELINE_ITEM], chat_model=model, arguments=["--answer-only"])

    assert outcome.status == 0, outcome.stderr
    assert outcome.report is not None
    parameters = outcome.report.parameters
    assert parameters.answer_only is True
    assert parameters.agent_mode is None
    [result] = outcome.report.items
    assert result.scores.citation_recall == 1.0
    # No tool was offered and no route asked for: one call, the answer.
    assert model.decisions == []
    assert len(model.prompts) == 1
    assert result.input_tokens == 120


async def test_an_answer_only_run_asks_no_route_for_a_question_a_table_answers(
    evaluate: Evaluate, regional_figures: str
) -> None:
    """The router would ask whether to query the table found; answer-only does not."""
    question = "How many customers does the West region have?"
    sheet_item = (
        "[[item]]\n"
        'id = "west-customers"\n'
        f'question = "{question}"\n'
        'expected_answer = "21,300."\n'
        f'expected_sources = [[{{ document = "{regional_figures}", sheet = "Spending" }}]]\n'
        'language = "en"\n'
        'type = "number"\n'
    )
    model = ByQuestionChatModel(
        replies={question: [Say("The West region has 21,300 customers.", citing=("West",))]},
        sql="SELECT region, customers FROM example_regional_figures_2023_sheet_1",
    )

    outcome = await evaluate([sheet_item], chat_model=model, arguments=["--answer-only"])

    assert outcome.report is not None
    assert outcome.report.items[0].error is None
    assert model.decisions == []


async def test_an_answer_only_run_rewrites_a_follow_up_before_searching_it(
    evaluate: Evaluate, english_report: str
) -> None:
    standalone = "What was the authority's revenue in 2023?"
    follow_up = item(
        "pipeline-then-revenue",
        "And what was its revenue?",
        [[(ENGLISH_REPORT.id, 5)]],
        type_="number",
        previous=PIPELINE_QUESTION,
    )
    model = ByQuestionChatModel(
        replies={PIPELINE_QUESTION: [PIPELINE], standalone: [REVENUE]},
        rewrites=[(PIPELINE_QUESTION, standalone)],
    )

    outcome = await evaluate([follow_up], chat_model=model, arguments=["--answer-only"])

    assert outcome.status == 0, outcome.stderr
    assert outcome.report is not None
    [result] = outcome.report.items
    assert result.answer == REVENUE.text
    assert result.scores.citation_recall == 1.0
    assert len(model.rewrites_asked) == 1
    assert model.decisions == []


async def test_an_answer_only_run_whose_model_fails_marks_the_item_and_fails(
    evaluate: Evaluate, english_report: str
) -> None:
    model = ByQuestionChatModel(error=RuntimeError("provider down"))

    outcome = await evaluate([PIPELINE_ITEM], chat_model=model, arguments=["--answer-only"])

    assert outcome.status == 1
    assert outcome.report is not None
    [failed] = outcome.report.items
    assert failed.error is not None
    assert "provider down" in failed.error
    assert failed.scores.answer_correctness == 0.0


async def test_an_answer_only_run_cannot_also_name_an_agent_mode(
    evaluate: Evaluate, english_report: str
) -> None:
    model = ByQuestionChatModel(replies={PIPELINE_QUESTION: [PIPELINE]})

    outcome = await evaluate(
        [PIPELINE_ITEM], chat_model=model, arguments=["--answer-only", "--agent-mode", "router"]
    )

    # Usage: two ways of answering at once is a mistake, not a run.
    assert outcome.status == 2
    assert "not allowed with argument" in outcome.stderr
    assert outcome.report is None
    assert model.prompts == []


async def test_a_follow_up_item_is_asked_after_its_previous_question_and_scored_alone(
    evaluate: Evaluate, english_report: str, judge: ScriptedJudgeModel
) -> None:
    standalone = "What was the authority's revenue in 2023?"
    follow_up = item(
        "pipeline-then-revenue",
        "And what was its revenue?",
        [[(ENGLISH_REPORT.id, 5)]],
        type_="number",
        previous=PIPELINE_QUESTION,
    )
    model = ByQuestionChatModel(
        replies={PIPELINE_QUESTION: [PIPELINE], standalone: [REVENUE]},
        rewrites=[(PIPELINE_QUESTION, standalone)],
    )

    outcome = await evaluate([follow_up], chat_model=model)

    assert outcome.status == 0, outcome.stderr
    assert outcome.report is not None
    [result] = outcome.report.items
    assert result.follow_up is True
    assert result.answer == REVENUE.text
    assert [place.model_dump() for place in result.cited] == [
        {"document": english_report, "page": 5}
    ]
    assert result.scores.citation_recall == 1.0
    # The follow-up as written is not what is searched.
    assert result.scores.retrieval_recall_at_k is None
    assert result.retrieved == []
    # The rewrite and the answer; the previous question's answer is not counted.
    assert result.input_tokens == 2 * 120
    assert judge.asked("correctness") == 1
    # Judged as asked: after the question it follows.
    [correctness] = [prompt for prompt in judge.prompts if "<expected_answer>" in prompt]
    assert PIPELINE_QUESTION in correctness


async def test_a_follow_up_item_whose_previous_question_fails_is_an_error_with_its_time_counted(
    evaluate: Evaluate, english_report: str
) -> None:
    follow_up = item(
        "pipeline-then-revenue",
        "And what was its revenue?",
        [[(ENGLISH_REPORT.id, 5)]],
        previous=PIPELINE_QUESTION,
    )
    # No reply for the previous question: the model fails on it.
    model = ByQuestionChatModel(replies={"revenue": [REVENUE]})

    outcome = await evaluate([follow_up], chat_model=model)

    assert outcome.status == 1
    assert outcome.report is not None
    [result] = outcome.report.items
    assert result.error is not None
    assert result.error.startswith("the previous question failed")
    assert result.latency_seconds > 0
    # The model was asked; what it counted is not known.
    assert result.input_tokens is None
    assert result.cost_usd is None


@pytest.mark.parametrize(
    ("arguments", "items", "says"),
    [
        # A chat model the price table has no price for.
        (["--chat-model", "unpriced-model"], [PIPELINE_ITEM], "no price for the chat model"),
        # An embedding model nothing in the database was embedded with.
        (["--embedding-model", "other/model"], [PIPELINE_ITEM], "Nothing is embedded with"),
        # A full-text configuration Postgres does not have.
        (["--full-text-arabic", "klingon"], [PIPELINE_ITEM], "no full-text configuration"),
        # One Postgres has, but the chunks were indexed under another:
        # questions and chunks would be parsed two ways.
        (["--full-text-english", "simple"], [PIPELINE_ITEM], "not indexed under them"),
        # The way out is `index`, which keeps every model's embeddings, not
        # `chunk`, which deletes them.
        (["--full-text-english", "simple"], [PIPELINE_ITEM], "app.ingestion index"),
        (["--item", "no-such-item"], [PIPELINE_ITEM], "no eval item has the id no-such-item"),
        # An expected source in a document the manifest does not list.
        ([], [item("typo", PIPELINE_QUESTION, [[("no-such-document", 1)]])], "not in the sources"),
    ],
)
async def test_a_run_that_cannot_start_says_why_and_asks_nothing(
    evaluate: Evaluate,
    english_report: str,
    arguments: list[str],
    items: list[str],
    says: str,
) -> None:
    chat_model = ByQuestionChatModel(replies={PIPELINE_QUESTION: [PIPELINE]})

    outcome = await evaluate(items, arguments=arguments, chat_model=chat_model)

    assert outcome.status == 1
    assert says in outcome.stderr
    assert outcome.report is None
    assert chat_model.prompts == []


async def test_a_run_in_which_an_item_ends_in_an_error_writes_its_file_and_fails(
    evaluate: Evaluate, english_report: str
) -> None:
    chat_model = ByQuestionChatModel(error=RuntimeError("provider down"))

    outcome = await evaluate([PIPELINE_ITEM], chat_model=chat_model)

    assert outcome.status == 1
    assert "1 items ended in an error" in outcome.stderr
    assert outcome.report is not None
    [failed] = outcome.report.items
    assert failed.error is not None
    assert failed.scores.answer_correctness == 0.0
    assert outcome.report.summary.errors == 1


async def test_a_judge_that_fails_marks_its_item_and_the_run_still_writes_its_file(
    evaluate: Evaluate, english_report: str, judge: ScriptedJudgeModel
) -> None:
    judge.error = RuntimeError("judge overloaded")

    outcome = await evaluate(
        [PIPELINE_ITEM, REFUSAL_ITEM],
        replies={PIPELINE_QUESTION: [PIPELINE], REFUSAL_QUESTION: None},
    )

    assert outcome.status == 1
    assert outcome.report is not None
    failed, refusal = outcome.report.items
    assert failed.error is not None
    assert "judge overloaded" in failed.error
    assert failed.answer == PIPELINE.text
    assert failed.scores.answer_correctness is None
    assert refusal.error is None
    assert refusal.scores.refusal_correct is True


async def test_a_failed_support_check_keeps_the_correctness_verdict(
    evaluate: Evaluate, english_report: str, judge: ScriptedJudgeModel
) -> None:
    judge.error = RuntimeError("judge overloaded")
    judge.failing = "support"

    outcome = await evaluate([PIPELINE_ITEM], replies={PIPELINE_QUESTION: [PIPELINE]})

    assert outcome.status == 1
    assert outcome.report is not None
    (failed,) = outcome.report.items
    assert failed.error == "support check failed: judge overloaded"
    assert failed.scores.answer_correctness == 1.0
    assert failed.scores.support is None


class FirstCallFailingReranker(OrderKeepingReranker):
    """Fails the first question it is given, as a re-ranker out of memory would."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    @override
    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("out of memory")
        return await super().score(question, texts)


async def test_a_failed_retrieval_call_marks_its_item_and_the_answer_is_still_scored(
    evaluate: Evaluate, english_report: str
) -> None:
    # The harness's own retrieval call comes before the answer's, so only
    # it fails.
    outcome = await evaluate(
        [PIPELINE_ITEM],
        replies={PIPELINE_QUESTION: [PIPELINE]},
        reranker=FirstCallFailingReranker(),
    )

    assert outcome.status == 1
    assert outcome.report is not None
    (failed,) = outcome.report.items
    assert failed.error == "retrieval failed: out of memory"
    assert failed.retrieved == []
    assert failed.scores.retrieval_recall_at_k is None
    assert failed.scores.answer_correctness == 1.0
    assert failed.scores.citation_recall == 1.0


async def test_a_follow_up_item_whose_previous_question_fails_before_the_model_costs_nothing(
    evaluate: Evaluate, english_report: str
) -> None:
    follow_up = item(
        "pipeline-then-cost",
        "And what did it cost?",
        [[(ENGLISH_REPORT.id, 5)]],
        previous=PIPELINE_QUESTION,
    )

    # A follow-up has no retrieval call of the harness's own, so the first
    # re-ranking is the previous question's: it fails before any model.
    outcome = await evaluate([follow_up], replies={}, reranker=FirstCallFailingReranker())

    assert outcome.report is not None
    [result] = outcome.report.items
    assert result.error is not None
    assert result.error.startswith("the previous question failed")
    assert (result.input_tokens, result.output_tokens, result.cost_usd) == (0, 0, 0.0)
