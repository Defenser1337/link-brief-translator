"""Prompt templates."""

from __future__ import annotations

import pytest

from lbt.llm.prompts import (
    language_name,
    map_messages,
    merge_notes_messages,
    reduce_messages,
    refine_messages,
    summarize_messages,
    translate_messages,
)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("en", "English"),
        ("RU", "Russian"),
        ("de", "German"),
        ("zh", "Chinese"),
        ("xx", "xx"),
        (None, "English"),
    ],
)
def test_language_name(code: str | None, expected: str) -> None:
    assert language_name(code) == expected


def test_summarize_prompt_mentions_language_and_text() -> None:
    messages = summarize_messages("Article body.", language="ru", max_bullets=5, focus="pricing")
    system, user = messages

    assert system.role == "system"
    assert "Russian" in system.content
    assert "JSON" in system.content
    assert "at most 5 bullets" in system.content
    assert "Article body." in user.content
    assert "pricing" in user.content


def test_map_prompt_is_plain_bullets() -> None:
    messages = map_messages("chunk text", language="en", part=2, total=5)
    assert "part 2 of 5" in messages[1].content
    assert "JSON" not in messages[0].content


def test_reduce_prompt_lists_all_parts() -> None:
    messages = reduce_messages(["- a", "- b", "- c"], language="en")
    user = messages[1].content
    assert user.count("<notes part=") == 3
    assert "JSON" in messages[0].content


def test_merge_notes_prompt_asks_for_plain_notes() -> None:
    messages = merge_notes_messages(["- a", "- b"], language="en")
    assert "<notes part=" in messages[1].content
    assert "JSON" not in messages[0].content


def test_refine_prompt_contains_current_summary_and_next_part() -> None:
    messages = refine_messages('{"title": "T"}', "new text", language="de", max_bullets=4)
    user = messages[1].content
    assert "German" in messages[0].content
    assert '{"title": "T"}' in user
    assert "new text" in user
    assert "JSON" in user


def test_translate_prompt_targets_language() -> None:
    messages = translate_messages("Hello", target_language="ru")
    assert "Russian" in messages[0].content
    assert "Hello" in messages[1].content
