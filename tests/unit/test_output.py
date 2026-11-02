"""Summary output parsing (JSON first, plain-text fallback)."""

from __future__ import annotations

import json

from lbt.llm.output import parse_summary


def test_parses_clean_json() -> None:
    summary = parse_summary('{"title": "IR", "tldr": "Short.", "bullets": ["a", "b"]}')
    assert summary.title == "IR"
    assert summary.tldr == "Short."
    assert summary.bullets == ("a", "b")
    assert summary.raw.startswith("{")


def test_parses_fenced_json() -> None:
    text = '```json\n{"title": "IR", "tldr": "Short.", "bullets": ["a"]}\n```'
    summary = parse_summary(text)
    assert summary.title == "IR"
    assert summary.bullets == ("a",)


def test_parses_json_with_surrounding_text() -> None:
    text = 'Here is the summary:\n{"title": "IR", "tldr": "Short.", "bullets": ["a"]}\nThanks!'
    summary = parse_summary(text)
    assert summary.title == "IR"
    assert summary.tldr == "Short."


def test_accepts_alternative_key_names() -> None:
    text = '{"heading": "IR", "summary": "Short.", "key_points": ["a", "b"]}'
    summary = parse_summary(text)
    assert summary.title == "IR"
    assert summary.tldr == "Short."
    assert summary.bullets == ("a", "b")


def test_accepts_bullets_as_multiline_string() -> None:
    text = '{"title": "T", "tldr": "S", "bullets": "- one\\n- two"}'
    summary = parse_summary(text)
    assert summary.bullets == ("one", "two")


def test_strips_bullet_prefixes() -> None:
    summary = parse_summary('{"title": "T", "tldr": "S", "bullets": ["- x", "2. y", "• z"]}')
    assert summary.bullets == ("x", "y", "z")


def test_falls_back_to_plain_text() -> None:
    summary = parse_summary("Article title\nThis is a plain summary.\n- fact one\n- fact two")
    assert summary.title == "Article title"
    assert summary.tldr == "This is a plain summary."
    assert summary.bullets == ("fact one", "fact two")


def test_falls_back_when_json_is_invalid() -> None:
    summary = parse_summary('{"title": broken')
    assert summary.title == '{"title": broken'
    assert summary.tldr == '{"title": broken'


def test_falls_back_when_json_has_no_known_keys() -> None:
    summary = parse_summary('{"foo": "bar"}')
    assert summary.raw == '{"foo": "bar"}'
    assert summary.title == '{"foo": "bar"}'


def test_as_text_and_to_dict() -> None:
    summary = parse_summary('{"title": "IR", "tldr": "Short.", "bullets": ["a", "b"]}')
    assert summary.as_text() == "# IR\n\nShort.\n\n- a\n- b"
    assert summary.to_dict() == {"title": "IR", "tldr": "Short.", "bullets": ["a", "b"]}


def test_max_bullets_is_enforced_and_raw_is_rewritten() -> None:
    summary = parse_summary(
        '{"title": "IR", "tldr": "Short.", "bullets": ["a", "b", "c"]}',
        max_bullets=2,
    )
    assert summary.bullets == ("a", "b")
    assert json.loads(summary.raw) == {"title": "IR", "tldr": "Short.", "bullets": ["a", "b"]}


def test_empty_text() -> None:
    summary = parse_summary("")
    assert summary.title == ""
    assert summary.tldr == ""
    assert summary.bullets == ()
