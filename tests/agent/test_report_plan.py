"""
Unit tests for the sections a report is planned with, as kept from the
model's plan, and for the one-line text a heading or paragraph becomes. No
app, no database, no model.
"""

from typing import Any

import pytest

from app.agent.report import (
    MAX_HEADING_CHARACTERS,
    MAX_SECTIONS,
    PlannedSection,
    markdown_line,
    one_line,
    planned_sections,
)
from app.agent.tools import MAX_SEARCH_CHARACTERS

TOPIC = "the water authority's year"


def plan(*sections: tuple[str, str]) -> dict[str, Any]:
    return {"sections": [{"heading": h, "search": s} for h, s in sections]}


@pytest.mark.parametrize(
    ("model_plan", "kept"),
    [
        pytest.param(
            plan(("Maintenance", "pipeline"), ("المالية", "الإيرادات")),
            [PlannedSection("Maintenance", "pipeline"), PlannedSection("المالية", "الإيرادات")],
            id="as-planned-in-either-language",
        ),
        # Five at most, whatever the model plans.
        pytest.param(
            plan(*((f"Part {n}", f"search {n}") for n in range(9))),
            [PlannedSection(f"Part {n}", f"search {n}") for n in range(MAX_SECTIONS)],
            id="capped",
        ),
        # A heading once: two sections under one heading would read as one.
        pytest.param(
            plan(("Finances", "revenue"), ("Finances", "costs")),
            [PlannedSection("Finances", "revenue")],
            id="heading-once",
        ),
        # Nothing to search with, or more than a search may be, or no heading.
        pytest.param(
            plan(("Empty", "  "), ("Long", "x" * (MAX_SEARCH_CHARACTERS + 1)), ("  ", "pipeline")),
            [PlannedSection(TOPIC, TOPIC)],
            id="unusable-sections-fall-back",
        ),
        pytest.param(
            plan(("x" * (MAX_HEADING_CHARACTERS + 50), "pipeline")),
            [PlannedSection("x" * MAX_HEADING_CHARACTERS, "pipeline")],
            id="long-heading-cut",
        ),
        pytest.param({"chapters": []}, [PlannedSection(TOPIC, TOPIC)], id="not-a-plan"),
        pytest.param(None, [PlannedSection(TOPIC, TOPIC)], id="no-reply"),
    ],
)
def test_the_sections_kept_from_a_plan(model_plan: object, kept: list[PlannedSection]) -> None:
    assert planned_sections(model_plan, TOPIC) == kept


@pytest.mark.parametrize(
    ("written", "line"),
    [
        ("## Injected\n\nText.", "Injected Text."),
        ("  ### العنوان\nنص  ", "العنوان نص"),
        ("Plain prose.", "Plain prose."),
        ("#", ""),
        # Marks after marks: still no heading.
        ("# # Heading", "Heading"),
    ],
)
def test_text_from_the_model_becomes_one_line_with_no_heading_mark(written: str, line: str) -> None:
    assert one_line(written) == line


@pytest.mark.parametrize(
    ("line", "markdown"),
    [
        ("Plain prose.", "Plain prose."),
        ("نص عادي.", "نص عادي."),
        # A fence that never closed would make the rest of the report code.
        ("```python The pipeline", "\\```python The pipeline"),
        ("~~~ The pipeline", "\\~~~ The pipeline"),
        ("> quoted", "\\> quoted"),
        ("- listed", "\\- listed"),
        ("+ listed", "\\+ listed"),
        ("* listed", "\\* listed"),
        ("---", "\\---"),
        ("* * *", "\\* * *"),
        # An HTML block would run on to the end of the report.
        ("<!-- a note", "\\<!-- a note"),
        ("<pre> the pipeline", "\\<pre> the pipeline"),
        # Marks that open no block are left as they are.
        ("**Note:** the pipeline", "**Note:** the pipeline"),
        ("-5 percent on the year", "-5 percent on the year"),
        ("--- not a rule", "--- not a rule"),
        ("=== underlined", "\\=== underlined"),
        ("| a | table |", "\\| a | table |"),
        ("1. numbered", "1\\. numbered"),
        ("12) numbered", "12\\) numbered"),
        ("٣. مرقّم", "٣\\. مرقّم"),
        # A figure that starts a sentence is not a list.
        ("1,930 bursts were repaired.", "1,930 bursts were repaired."),
        ("2023 was a good year.", "2023 was a good year."),
    ],
)
def test_a_line_opens_no_markdown_block_of_its_own(line: str, markdown: str) -> None:
    assert markdown_line(line) == markdown
