"""
The conversation endpoints, over HTTP: listing conversations and fetching
one with its turns. The conversations are put in as rows; asking questions
that make them is tested in test_follow_ups.py.
"""

from datetime import UTC, datetime

import pytest
from httpx import AsyncClient

from tests.conversations.conftest import CITATION, MakeConversation, PastQuestion
from tests.helpers import CONVERSATIONS

pytestmark = pytest.mark.anyio

UNKNOWN_THREAD = "00000000-0000-4000-8000-000000000000"


def day(number: int) -> datetime:
    return datetime(2026, 3, number, tzinfo=UTC)


# --- GET /conversations ---


async def test_with_no_conversations_the_list_is_empty(client: AsyncClient) -> None:
    response = await client.get(CONVERSATIONS)

    assert response.status_code == 200
    assert response.json() == []


async def test_conversations_are_listed_latest_first_titled_by_their_first_question(
    client: AsyncClient, make_conversation: MakeConversation
) -> None:
    older = await make_conversation(
        [PastQuestion("كم بلغت إيرادات الهيئة؟"), PastQuestion("وفي عام 2022؟")],
        updated_at=day(1),
    )
    newer = await make_conversation(
        [PastQuestion("How much pipeline was replaced?")], updated_at=day(2)
    )

    response = await client.get(CONVERSATIONS)

    assert response.status_code == 200
    assert [(item["thread_id"], item["title"], item["turns"]) for item in response.json()] == [
        (newer, "How much pipeline was replaced?", 1),
        (older, "كم بلغت إيرادات الهيئة؟", 2),
    ]


async def test_the_list_is_cut_at_the_limit_asked_for(
    client: AsyncClient, make_conversation: MakeConversation
) -> None:
    latest = [
        await make_conversation([PastQuestion(f"Question {number}?")], updated_at=day(number))
        for number in range(1, 4)
    ][::-1]

    response = await client.get(CONVERSATIONS, params={"limit": 2})

    assert [item["thread_id"] for item in response.json()] == latest[:2]


@pytest.mark.parametrize("limit", ["0", "101", "all"])
async def test_a_limit_out_of_range_is_rejected(client: AsyncClient, limit: str) -> None:
    response = await client.get(CONVERSATIONS, params={"limit": limit})

    assert response.status_code == 422


# --- GET /conversations/{thread_id} ---


async def test_a_conversation_is_fetched_with_its_turns_in_order_and_their_citations(
    client: AsyncClient, make_conversation: MakeConversation
) -> None:
    thread_id = await make_conversation(
        [
            PastQuestion("How much pipeline was replaced?"),
            PastQuestion(
                "وماذا عن عام 2024؟",
                answer="لا تحتوي الوثائق على إجابة عن هذا السؤال.",
                refusal=True,
            ),
        ]
    )

    response = await client.get(f"{CONVERSATIONS}/{thread_id}")

    assert response.status_code == 200
    conversation = response.json()
    assert conversation["thread_id"] == thread_id
    answered, refused = conversation["turns"]
    assert (answered["position"], answered["question"], answered["refusal"]) == (
        1,
        "How much pipeline was replaced?",
        False,
    )
    assert answered["sentences"] == [{"text": answered["answer"], "handles": ["P1"]}]
    assert answered["citations"] == [CITATION]
    assert (refused["position"], refused["question"], refused["refusal"]) == (
        2,
        "وماذا عن عام 2024؟",
        True,
    )
    assert refused["answer"] == "لا تحتوي الوثائق على إجابة عن هذا السؤال."
    assert refused["sentences"] == refused["citations"] == []


async def test_an_unknown_conversation_is_not_found(client: AsyncClient) -> None:
    response = await client.get(f"{CONVERSATIONS}/{UNKNOWN_THREAD}")

    assert response.status_code == 404


async def test_a_thread_id_that_is_not_one_is_rejected(client: AsyncClient) -> None:
    response = await client.get(f"{CONVERSATIONS}/not-a-thread")

    assert response.status_code == 422
