"""Token-aware chunking."""

from __future__ import annotations

import pytest

from lbt.chunk import chunk_text, estimate_tokens
from lbt.chunk.chunker import DEFAULT_MAX_TOKENS


def test_estimate_tokens_grows_with_text() -> None:
    assert estimate_tokens("") == 0
    short = estimate_tokens("hello world")
    long = estimate_tokens("hello world " * 100)
    assert 0 < short < long


def test_empty_text_has_no_chunks() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_short_text_is_one_chunk() -> None:
    text = "First sentence. Second sentence.\n\nNew paragraph."
    chunks = chunk_text(text, max_tokens=100)

    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert chunks[0].text == text
    assert chunks[0].token_estimate == estimate_tokens(text)


def test_long_text_is_split_within_budget() -> None:
    sentence = "Information retrieval systems rank documents by relevance. "
    text = sentence * 200

    chunks = chunk_text(text, max_tokens=100, overlap_tokens=20)

    assert len(chunks) > 3
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(c.token_estimate <= 100 for c in chunks)


def test_chunks_cover_the_whole_document() -> None:
    sentences = [f"Sentence number {i} is here." for i in range(120)]
    chunks = chunk_text(" ".join(sentences), max_tokens=60, overlap_tokens=0)
    joined = " ".join(c.text for c in chunks)

    for i in range(120):
        assert f"Sentence number {i} is here." in joined


def test_consecutive_chunks_overlap() -> None:
    sentences = [f"Sentence number {i} is here." for i in range(80)]
    chunks = chunk_text(" ".join(sentences), max_tokens=50, overlap_tokens=25)

    assert len(chunks) > 1
    overlap = set(chunks[0].text.split(". ")) & set(chunks[1].text.split(". "))
    assert overlap, "expected at least one repeated sentence between chunks"


def test_no_overlap_when_disabled() -> None:
    sentences = [f"Unique sentence {i} appears once." for i in range(60)]
    chunks = chunk_text(" ".join(sentences), max_tokens=40, overlap_tokens=0)

    assert len(chunks) > 1
    first = set(chunks[0].text.split(". "))
    second = set(chunks[1].text.split(". "))
    assert not first & second


def test_single_huge_sentence_is_hard_split() -> None:
    text = "word " * 500
    chunks = chunk_text(text, max_tokens=50, overlap_tokens=10)

    assert len(chunks) > 1
    assert all(c.token_estimate <= 50 for c in chunks)


def test_paragraph_breaks_preserved_when_chunks_allow() -> None:
    text = "First paragraph sentence.\n\nSecond paragraph sentence."
    assert chunk_text(text, max_tokens=100)[0].text == text


def test_default_budget_is_reasonable() -> None:
    text = "Sentence about retrieval. " * 500
    chunks = chunk_text(text)
    assert len(chunks) > 1
    assert all(c.token_estimate <= DEFAULT_MAX_TOKENS for c in chunks)


def test_invalid_max_tokens() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        chunk_text("text", max_tokens=0)


def test_overlap_is_capped_at_half_the_budget() -> None:
    text = "Sentence one here. Sentence two here. Sentence three here."
    chunks = chunk_text(text, max_tokens=20, overlap_tokens=10_000)
    assert len(chunks) == 1 or all(c.token_estimate <= 20 for c in chunks)
