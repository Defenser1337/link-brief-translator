"""Token-aware paragraph chunking.

Token counts are estimated (no tokenizer dependency): roughly one token per word
plus one per four characters, which is a safe over-estimate for English/Russian
text and keeps chunks inside small model context windows.

Chunks are built from whole sentences, so a chunk never cuts a sentence in the
middle unless a single sentence is longer than the chunk budget. Consecutive
chunks overlap by a few sentences to preserve context for ``map-reduce``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from lbt.logging import get_logger

logger = get_logger(__name__)

#: Default chunk size in estimated tokens (fits Qwen2.5 1.5B comfortably).
DEFAULT_MAX_TOKENS = 800
DEFAULT_OVERLAP_TOKENS = 100

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
# Split after sentence-final punctuation when the next sentence starts with an
# uppercase letter/digit or a quote (Latin and Cyrillic scripts).
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u2026])\s+(?=[\"'(A-Z\u0410-\u042f0-9])")
_WORD_RE = re.compile(r"\S+")


def estimate_tokens(text: str) -> int:
    """Estimate the number of LLM tokens in ``text``."""
    if not text:
        return 0
    words = len(_WORD_RE.findall(text))
    by_chars = math.ceil(len(text) / 4)
    return max(words, by_chars)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A contiguous slice of the document."""

    index: int
    text: str
    token_estimate: int

    def __len__(self) -> int:
        return len(self.text)


@dataclass(frozen=True, slots=True)
class _Unit:
    """A sentence plus the paragraph it belongs to (for line breaks)."""

    text: str
    paragraph: int
    tokens: int


def _split_sentences(paragraph: str) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph)]
    return [s for s in sentences if s]


def _hard_split(text: str, max_tokens: int) -> list[str]:
    """Split an over-long sentence on word boundaries.

    Tracks both words and characters so that the same ``max(words, chars/4)``
    estimate used everywhere stays within budget.
    """
    pieces: list[str] = []
    current: list[str] = []
    words = 0
    chars = 0

    for word in _WORD_RE.findall(text):
        new_words = words + 1
        new_chars = chars + (1 if chars else 0) + len(word)
        if current and max(new_words, math.ceil(new_chars / 4)) > max_tokens:
            pieces.append(" ".join(current))
            current, words, chars = [], 0, 0
            new_words = 1
            new_chars = len(word)
        current.append(word)
        words, chars = new_words, new_chars

    if current:
        pieces.append(" ".join(current))
    return pieces


def _units(text: str, max_tokens: int) -> list[_Unit]:
    units: list[_Unit] = []
    for paragraph_index, paragraph in enumerate(_PARAGRAPH_SPLIT_RE.split(text)):
        for sentence in _split_sentences(paragraph.replace("\n", " ").strip()):
            tokens = estimate_tokens(sentence)
            if tokens > max_tokens:
                pieces = _hard_split(sentence, max_tokens)
            else:
                pieces = [sentence]
            for piece in pieces:
                units.append(_Unit(piece, paragraph_index, estimate_tokens(piece)))
    return units


def chunk_text(
    text: str,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Split ``text`` into chunks of at most ``max_tokens`` estimated tokens."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    overlap_tokens = max(0, min(overlap_tokens, max_tokens // 2))

    units = _units(text, max_tokens)
    if not units:
        return []

    chunks: list[Chunk] = []
    current: list[_Unit] = []
    current_tokens = 0

    def flush() -> None:
        if current:
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text=_render(current),
                    token_estimate=current_tokens,
                )
            )

    for unit in units:
        if current and current_tokens + unit.tokens > max_tokens:
            flush()
            current, current_tokens = _overlap_tail(current, overlap_tokens)
        current.append(unit)
        current_tokens += unit.tokens

    flush()
    logger.debug(
        "chunk.done",
        chars=len(text),
        chunks=len(chunks),
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
    return chunks


def _render(units: list[_Unit]) -> str:
    """Join units, restoring paragraph breaks where they existed."""
    parts: list[str] = []
    previous_paragraph: int | None = None
    for unit in units:
        if parts and previous_paragraph is not None and unit.paragraph != previous_paragraph:
            parts.append("\n\n")
        elif parts:
            parts.append(" ")
        parts.append(unit.text)
        previous_paragraph = unit.paragraph
    return "".join(parts).strip()


def _overlap_tail(units: list[_Unit], overlap_tokens: int) -> tuple[list[_Unit], int]:
    """Return the trailing units of ``units`` that fit into ``overlap_tokens``."""
    if overlap_tokens <= 0 or len(units) <= 1:
        return [], 0
    tail: list[_Unit] = []
    tokens = 0
    for unit in reversed(units):
        if tokens + unit.tokens > overlap_tokens:
            break
        tail.insert(0, unit)
        tokens += unit.tokens
        if len(tail) == len(units):  # keep at least one new sentence per chunk
            tail.pop(0)
            tokens -= unit.tokens
            break
    return tail, tokens
