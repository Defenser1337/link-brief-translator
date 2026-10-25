"""Regex cleaning pipeline."""

from __future__ import annotations

import pytest

from lbt.clean import TextCleaner, clean_text, normalize_unicode


def test_normalize_unicode_replaces_typographic_characters() -> None:
    text = normalize_unicode("\u201cQuote\u201d \u2014 dash\u2026 with\u00a0nbsp")
    assert text == '"Quote" - dash... with nbsp'


def test_removes_boilerplate_lines() -> None:
    text = (
        "Real article sentence.\n"
        "Share this article\n"
        "Advertisement\n"
        "Subscribe to our newsletter\n"
        "https://example.com/tracking\n"
        "Another real sentence.\n"
    )
    cleaned = clean_text(text)
    assert cleaned == "Real article sentence.\nAnother real sentence."


def test_removes_inline_citations() -> None:
    text = "Retrieval models rank documents[1], and evaluation matters [12]. [edit]"
    cleaned = clean_text(text)
    assert "[" not in cleaned
    assert "Retrieval models rank documents" in cleaned


def test_joins_hyphenated_line_breaks() -> None:
    assert clean_text("informa-\ntion retrieval") == "information retrieval"


def test_collapses_whitespace_and_blank_lines() -> None:
    text = "Title\n\n\n\nBody    with   spaces\tand tabs\n"
    assert clean_text(text) == "Title\n\nBody with spaces and tabs"


def test_removes_duplicate_paragraphs() -> None:
    paragraph = "Cookie banners appear on every page of this site and are annoying."
    text = f"Intro paragraph.\n{paragraph}\nBody paragraph.\n{paragraph}"
    result = TextCleaner().clean(text)
    assert result.text.casefold().count(paragraph.casefold()) == 1
    assert result.stats.duplicate_paragraphs == 1


def test_duplicates_can_be_kept() -> None:
    paragraph = "This sentence is intentionally repeated by the author."
    text = f"{paragraph}\n{paragraph}"
    cleaner = TextCleaner(remove_duplicate_paragraphs=False)
    assert cleaner.clean(text).text.count(paragraph) == 2


def test_strips_control_and_zero_width_characters() -> None:
    cleaned = clean_text("A\u200bB\x07C\ufeffD")
    assert cleaned == "ABCD"


def test_stats_reported() -> None:
    result = TextCleaner().clean("Kept line.\nAdvertisement\n")
    assert result.stats.input_chars > result.stats.output_chars
    assert result.stats.removed_lines == 1
    assert result.stats.output_chars == len(result.text)


@pytest.mark.parametrize("text", ["", "   ", "\n\n\n"])
def test_empty_input(text: str) -> None:
    assert clean_text(text) == ""


def test_all_boilerplate_results_in_empty_text() -> None:
    assert clean_text("Advertisement\nShare this article\n") == ""


def test_min_line_chars_drops_short_lines() -> None:
    cleaner = TextCleaner(min_line_chars=10)
    assert cleaner.clean("Hi\nThis line is long enough.").text == "This line is long enough."


def test_long_ellipsis_preserved() -> None:
    assert clean_text("Wait...") == "Wait..."
