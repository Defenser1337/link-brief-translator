"""Regex-based text cleaning pipeline.

The cleaner takes extracted text and removes the noise that hurts small local
models: typographic characters, closing-page boilerplate, inline citations,
repeated paragraphs and broken whitespace. Everything happens on plain text, so
the pipeline stays deterministic and cheap.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from lbt.logging import get_logger

logger = get_logger(__name__)

#: Characters that are never useful in article text.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")
_WHITESPACE_RE = re.compile(r"[^\S\n]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_LONE_URL_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE)

#: Inline artefacts: citations, "edit" links, bracketed references.
_CITATION_RE = re.compile(
    r"\[\s*\d{1,3}(?:\s*[,\u2013-]\s*\d{1,3})*\s*\]|\[\s*(?:citation needed|edit|note \d+)\s*\]",
    re.IGNORECASE,
)
_REFERENCE_MARK_RE = re.compile(r"[\[(]\s*(?:edit|edit source)\s*[\])]", re.IGNORECASE)

#: Lines that are boilerplate on their own (matched against the whole line).
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"share(?: this (?:article|post))?"
    r"|tweet"
    r"|subscribe(?: to .*)?"
    r"|sign up(?: for .*)?"
    r"|advertisement"
    r"|read more(?: .*)?"
    r"|related(?: articles| posts| stories)?"
    r"|recommended(?: for you| reading)?"
    r"|accept (?:all )?cookies"
    r"|we use cookies.*"
    r"|cookie (?:policy|settings)"
    r"|skip to (?:main )?content"
    r"|jump to (?:navigation|search)"
    r"|back to top"
    r"|print this page"
    r"|download (?:pdf|article)"
    r"|table of contents"
    r"|contents"
    r")\s*[.!:]?\s*$",
    re.IGNORECASE,
)

#: Sentence-final followed by a lower-case continuation means a hyphenated break.
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
_MULTI_PUNCT_RE = re.compile(r"([!?,])\1{2,}")

_CHAR_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u2009": " ",
    "\u202f": " ",
    "\u00ad": "",
}


@dataclass(frozen=True, slots=True)
class CleaningStats:
    """What the cleaner did, for logging and tests."""

    input_chars: int
    output_chars: int
    removed_lines: int = 0
    duplicate_paragraphs: int = 0


@dataclass(frozen=True, slots=True)
class CleanedText:
    text: str
    stats: CleaningStats


def normalize_unicode(text: str) -> str:
    """Normalize compatibility forms and replace typographic characters."""
    text = unicodedata.normalize("NFKC", text)
    for source, target in _CHAR_REPLACEMENTS.items():
        text = text.replace(source, target)
    return text


def _is_boilerplate(line: str) -> bool:
    if _LONE_URL_RE.match(line):
        return True
    return bool(_BOILERPLATE_LINE_RE.match(line))


def clean_text(text: str) -> str:
    """Clean ``text`` and return the normalized result."""
    return TextCleaner().clean(text).text


class TextCleaner:
    """Configurable text cleaning pipeline."""

    def __init__(
        self, *, remove_duplicate_paragraphs: bool = True, min_line_chars: int = 0
    ) -> None:
        self._remove_duplicates = remove_duplicate_paragraphs
        self._min_line_chars = min_line_chars

    def clean(self, text: str) -> CleanedText:
        """Run the full pipeline over ``text``."""
        input_chars = len(text)
        if not text.strip():
            return CleanedText("", CleaningStats(input_chars, 0))

        text = normalize_unicode(text)
        text = _ZERO_WIDTH_RE.sub("", text)
        text = _CONTROL_RE.sub("", text)

        # Join words split across lines before treating lines as paragraphs.
        text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
        text = _CITATION_RE.sub(" ", text)
        text = _REFERENCE_MARK_RE.sub(" ", text)
        text = _MULTI_PUNCT_RE.sub(r"\1", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        kept: list[str] = []
        removed_lines = 0
        seen: set[str] = set()
        duplicate_paragraphs = 0
        seen_any = False

        for raw_line in text.split("\n"):
            line = _WHITESPACE_RE.sub(" ", raw_line).strip()
            if not line:
                kept.append("")
                continue
            if _is_boilerplate(line) or len(line) < self._min_line_chars:
                removed_lines += 1
                continue
            if self._remove_duplicates:
                key = line.casefold()
                if key in seen and len(key) > 20:
                    duplicate_paragraphs += 1
                    continue
                seen.add(key)
            kept.append(line)
            seen_any = True

        if not seen_any:
            return CleanedText(
                "", CleaningStats(input_chars, 0, removed_lines, duplicate_paragraphs)
            )

        cleaned = _BLANK_LINES_RE.sub("\n\n", "\n".join(kept)).strip()
        stats = CleaningStats(
            input_chars=input_chars,
            output_chars=len(cleaned),
            removed_lines=removed_lines,
            duplicate_paragraphs=duplicate_paragraphs,
        )
        logger.debug(
            "clean.done",
            input_chars=stats.input_chars,
            output_chars=stats.output_chars,
            removed_lines=stats.removed_lines,
            duplicate_paragraphs=stats.duplicate_paragraphs,
        )
        return CleanedText(cleaned, stats)
