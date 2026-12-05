"""
The app's own re-ranker, `CrossEncoderReranker`, with the library that runs
the model replaced by one that records how it is used. No model is loaded,
torch is not imported, and no database is touched.

A patch, because what is guarded here is what questions may cost the real
model, and the real model cannot be run in a test.
"""

import sys
import threading
import time
from collections.abc import Sequence
from types import ModuleType
from typing import ClassVar

import anyio
import anyio.to_thread
import huggingface_hub
import pytest

from app.retrieval.reranker import CrossEncoderReranker

pytestmark = pytest.mark.anyio

# The most tokens of a question and a text the model may read together.
# Written out rather than imported: what a pair costs grows with the square
# of this, so it must not grow by accident.
MOST_TOKENS = 1024


class _Scores:
    """What the library's `predict` returns, as far as the app reads it."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = scores

    def tolist(self) -> list[float]:
        return self._scores


class RecordingCrossEncoder:
    """Stands in for `sentence_transformers.CrossEncoder`."""

    loaded: ClassVar[list[RecordingCrossEncoder]] = []
    # Set by a test to keep a pass going until the test lets it end.
    hold: ClassVar[threading.Event | None] = None
    # Set by the first pass once it is under way.
    started: ClassVar[threading.Event] = threading.Event()

    def __init__(
        self, folder: str, *, local_files_only: bool = False, max_length: int | None = None
    ) -> None:
        self.folder = folder
        self.local_files_only = local_files_only
        self.max_length = max_length
        self.questions: list[str] = []
        self.reading = 0
        self.most_reading_at_once = 0
        self._count = threading.Lock()
        RecordingCrossEncoder.loaded.append(self)

    def predict(
        self, pairs: Sequence[tuple[str, str]], *, show_progress_bar: bool = False
    ) -> _Scores:
        with self._count:
            self.questions.extend({question for question, _ in pairs})
            self.reading += 1
            self.most_reading_at_once = max(self.most_reading_at_once, self.reading)
        self.started.set()
        if self.hold is not None:
            self.hold.wait(timeout=5)
        else:
            # Long enough for a second pass, were one let in, to overlap.
            time.sleep(0.02)
        with self._count:
            self.reading -= 1
        return _Scores([float(len(text)) for _, text in pairs])


class _Library(ModuleType):
    """All of sentence-transformers that the re-ranker imports."""

    CrossEncoder = RecordingCrossEncoder


@pytest.fixture
def cross_encoder(monkeypatch: pytest.MonkeyPatch) -> type[RecordingCrossEncoder]:
    monkeypatch.setattr(RecordingCrossEncoder, "loaded", [])
    monkeypatch.setattr(RecordingCrossEncoder, "hold", None)
    monkeypatch.setattr(RecordingCrossEncoder, "started", threading.Event())
    # In place of the whole library, so that importing it, and torch with
    # it, costs these tests nothing. The re-ranker imports it on first use.
    monkeypatch.setitem(sys.modules, "sentence_transformers", _Library("sentence_transformers"))
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda model, local_files_only: f"/weights/{model}"
    )
    return RecordingCrossEncoder


async def test_a_score_comes_back_for_each_text_in_order(
    cross_encoder: type[RecordingCrossEncoder],
) -> None:
    reranker = CrossEncoderReranker("test/reranker")

    scores = await reranker.score("كم كيلومتراً؟", ["four", "sixteen characters", ""])

    assert scores == [4.0, 18.0, 0.0]


async def test_the_model_is_loaded_once_from_the_folder_its_weights_are_in(
    cross_encoder: type[RecordingCrossEncoder],
) -> None:
    reranker = CrossEncoderReranker("test/reranker")

    await reranker.score("a question", ["a text"])
    await reranker.score("another", ["a text"])

    [model] = cross_encoder.loaded
    assert model.folder == "/weights/test/reranker"
    assert model.local_files_only is True


async def test_the_model_is_given_a_limit_on_the_tokens_of_a_pair(
    cross_encoder: type[RecordingCrossEncoder],
) -> None:
    """
    Left alone the library takes the model's own limit, 8,192. The longest
    question the route takes is 1,700 tokens in vocalised Arabic, and 30
    pairs of it with a chunk, in one pass, need gigabytes. Whether the
    library keeps to the limit it is given is not something a test without
    the model can see.
    """
    reranker = CrossEncoderReranker("test/reranker")

    await reranker.score("a question", ["a text"])

    [model] = cross_encoder.loaded
    assert model.max_length is not None
    assert model.max_length <= MOST_TOKENS


async def test_questions_asked_at_once_are_re_ranked_one_after_the_other(
    cross_encoder: type[RecordingCrossEncoder],
) -> None:
    """Each pass may take the memory the limit allows; eight at once take eight times it."""
    reranker = CrossEncoderReranker("test/reranker")
    results: list[list[float]] = []

    async def ask(number: int) -> None:
        results.append(await reranker.score(f"question {number}", ["text"]))

    async with anyio.create_task_group() as questions:
        for number in range(8):
            questions.start_soon(ask, number)

    [model] = cross_encoder.loaded
    assert results == [[4.0]] * 8
    assert model.most_reading_at_once == 1


async def test_questions_waiting_for_the_re_ranker_hold_none_of_the_shared_worker_threads(
    cross_encoder: type[RecordingCrossEncoder],
) -> None:
    """
    The attack: forty questions at once. Were each to wait its turn in one
    of the app's forty worker threads, nothing else that needs a thread
    would run until the last had been re-ranked.
    """
    reranker = CrossEncoderReranker("test/reranker")
    cross_encoder.hold = threading.Event()
    shared = anyio.to_thread.current_default_thread_limiter()
    held = None

    async with anyio.create_task_group() as questions:
        for number in range(8):
            questions.start_soon(reranker.score, f"question {number}", ["text"])
        # Until the first pass is under way and the rest are queued behind it.
        await anyio.to_thread.run_sync(cross_encoder.started.wait, 5)
        await anyio.sleep(0.05)
        held = shared.borrowed_tokens
        cross_encoder.hold.set()

    assert held == 0


async def test_a_question_given_up_on_while_it_waits_is_never_re_ranked(
    cross_encoder: type[RecordingCrossEncoder],
) -> None:
    """A caller who has gone must not cost a pass of the model, nor a place in the queue."""
    reranker = CrossEncoderReranker("test/reranker")
    cross_encoder.hold = threading.Event()
    waiting = anyio.CancelScope()

    async with anyio.create_task_group() as questions:
        questions.start_soon(reranker.score, "the first", ["text"])
        await anyio.to_thread.run_sync(cross_encoder.started.wait, 5)
        with waiting:
            questions.start_soon(_give_up_after, waiting, 0.05)
            await reranker.score("given up on", ["text"])
        cross_encoder.hold.set()

    [model] = cross_encoder.loaded
    assert waiting.cancelled_caught
    assert model.questions == ["the first"]


async def _give_up_after(scope: anyio.CancelScope, seconds: float) -> None:
    await anyio.sleep(seconds)
    scope.cancel()
