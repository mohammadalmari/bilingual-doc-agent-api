"""
Unit tests for `Found`, what the tools keep for one question: passage
handles, and how many passages and tool calls one question may have. No
app, no database.
"""

from app.agent.tools import MAX_PASSAGES, MAX_TOOL_CALLS, Found
from app.retrieval.service import PageLocation, Passage


def passage(chunk_id: int) -> Passage:
    return Passage(
        chunk_id=chunk_id,
        text=f"Passage {chunk_id}.",
        document_id="a-report",
        title_en="A report",
        title_ar=None,
        location=PageLocation(number=1, label=None),
        score=1.0,
    )


def test_a_passage_found_again_keeps_its_handle() -> None:
    found = Found()

    first = found.add(passage(7))
    again = found.add(passage(7))

    assert first == again == "P1"
    assert len(found.passages) == 1


def test_no_more_than_the_limit_of_passages_is_kept() -> None:
    found = Found()

    handles = [found.add(passage(chunk_id)) for chunk_id in range(MAX_PASSAGES + 5)]

    assert len(found.passages) == MAX_PASSAGES
    assert handles[MAX_PASSAGES:] == [None] * 5
    # One already kept still has its handle.
    assert found.add(passage(0)) == "P1"


def test_no_more_than_the_limit_of_tool_calls_is_allowed() -> None:
    found = Found()

    allowed = [found.take_call() for _ in range(MAX_TOOL_CALLS + 3)]

    assert allowed == [True] * MAX_TOOL_CALLS + [False] * 3
