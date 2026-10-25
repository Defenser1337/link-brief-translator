"""Boilerplate removal and main-content extraction.

``readability-lxml`` decides which part of the DOM is the article; this module
then turns it into plain text with paragraph boundaries preserved, which is what
the cleaning/chunking stages expect.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import lxml.html
from readability import Document

from lbt.errors import ExtractionError

#: Text shorter than this (in characters) is treated as a JS-rendered/thin page.
MIN_ARTICLE_CHARS = 400

_BLOCK_TAGS = frozenset(
    {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre", "td", "th", "dd", "dt"}
)
_DROP_TAGS = ("script", "style", "noscript", "template", "svg", "iframe", "form", "button")
_BLOCK_XPATH = " | ".join(f".//{tag}" for tag in sorted(_BLOCK_TAGS))

_WS_RE = re.compile(r"[^\S\n]+")
_SPACES_RE = re.compile(r" {2,}")
_NEWLINES_RE = re.compile(r"\n{3,}")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


@dataclass(frozen=True, slots=True)
class Article:
    """Extracted article payload."""

    url: str
    title: str
    text: str
    byline: str | None = None
    language: str | None = None
    excerpt: str | None = None

    @property
    def char_count(self) -> int:
        return len(self.text)


def normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces/tabs and normalize line endings."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = _WS_RE.sub(" ", text)
    text = _SPACES_RE.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    return _NEWLINES_RE.sub("\n\n", joined).strip()


def _parse(html: str) -> Any:
    """Parse an HTML document, tolerating snippets and empty input."""
    return lxml.html.fromstring(html or "<html></html>")


def _drop_boilerplate(root: Any) -> None:
    for tag in _DROP_TAGS:
        for element in root.xpath(f".//{tag}"):
            element.drop_tree()


def _blocks(root: Any) -> list[str]:
    """Return text of top-level block elements (no duplication of nested ones)."""
    texts: list[str] = []
    for element in root.xpath(_BLOCK_XPATH):
        if any(ancestor.tag in _BLOCK_TAGS for ancestor in element.iterancestors()):
            continue
        block = normalize_whitespace(element.text_content())
        if block:
            texts.append(block)
    return texts


def html_to_text(html: str) -> str:
    """Convert an HTML fragment to plain text with blank lines between blocks."""
    root = _parse(html)
    _drop_boilerplate(root)
    blocks = _blocks(root)
    if not blocks:
        plain = normalize_whitespace(root.text_content())
        blocks = [line for line in plain.split("\n") if line]
    text = "\n\n".join(blocks)
    return normalize_whitespace(text)


def _meta(root: Any, *names: str) -> str | None:
    """Return the first non-empty ``content`` of the given meta keys."""
    wanted = {name.lower() for name in names}
    for node in root.xpath("//meta"):
        key = (node.get("name") or node.get("property") or "").lower()
        if key in wanted:
            value = normalize_whitespace(node.get("content") or "")
            if value:
                return value
    return None


def _document_language(root: Any) -> str | None:
    languages = root.xpath("//html/@lang | //html/@xml:lang")
    for value in languages:
        cleaned = str(value).strip().lower()
        if cleaned:
            return cleaned.split("-")[0]
    return None


def extract_article(html: str, url: str) -> Article:
    """Extract the main article (title + text) from an HTML document.

    Readability's summary is preferred; when it yields too little text (common
    for very short pages or unusual markup) the whole body is used as a fallback.
    Raises :class:`ExtractionError` when nothing usable is left.
    """
    if not html or not html.strip():
        raise ExtractionError(f"Empty document for {url}")

    html = _HTML_COMMENT_RE.sub("", html)
    root = _parse(html)
    _drop_boilerplate(root)

    title = ""
    summary_html = ""
    try:
        document = Document(html)
        title = normalize_whitespace(document.short_title() or document.title() or "")
        summary_html = str(document.summary(html_partial=True) or "")
    except Exception:  # readability raises all sorts of errors on unusual markup
        title = ""

    text = html_to_text(summary_html) if summary_html else ""
    if len(text) < MIN_ARTICLE_CHARS:
        fallback = html_to_text(lxml.html.tostring(root, encoding="unicode"))
        if len(fallback) > len(text):
            text = fallback

    if not title:
        titles = root.xpath("//title/text()")
        title = normalize_whitespace(titles[0]) if titles else ""

    # Readability keeps the headline inside the body; avoid repeating it.
    if title and text.startswith(title):
        text = text[len(title) :].lstrip()

    if not text.strip():
        raise ExtractionError(f"No article text could be extracted from {url}")

    return Article(
        url=url,
        title=title,
        text=text,
        byline=_meta(root, "author", "article:author", "byline"),
        language=_document_language(root) or _meta(root, "content-language"),
        excerpt=_meta(root, "description", "og:description"),
    )


def plain_text_length(html: str) -> int:
    """Cheap estimate of visible text length (used for JS-render detection)."""
    root = _parse(html)
    _drop_boilerplate(root)
    return len(normalize_whitespace(root.text_content()))


def is_thin(html: str, *, min_chars: int = MIN_ARTICLE_CHARS) -> bool:
    """True when the page probably needs JS rendering to show its content."""
    return plain_text_length(html) < min_chars
