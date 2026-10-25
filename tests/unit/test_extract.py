"""Article extraction and text conversion."""

from __future__ import annotations

from pathlib import Path

import pytest

from lbt.errors import ExtractionError
from lbt.fetch.extract import extract_article, html_to_text, is_thin, normalize_whitespace

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


@pytest.fixture(scope="module")
def article_html() -> str:
    return (FIXTURES / "article.html").read_text(encoding="utf-8")


def test_extract_article_main_content(article_html: str) -> None:
    article = extract_article(article_html, "https://en.wikipedia.org/wiki/Information_retrieval")

    assert "information retrieval" in article.title.lower()
    assert "Vannevar Bush" in article.text
    assert "History" in article.text
    assert article.char_count > 300


def test_extract_article_drops_boilerplate(article_html: str) -> None:
    text = extract_article(article_html, "https://example.com/a").text
    assert "Main page" not in text
    assert "Random article" not in text
    assert "window.__config" not in text
    assert "display: none" not in text


def test_extract_article_metadata(article_html: str) -> None:
    article = extract_article(article_html, "https://example.com/a")
    assert article.url == "https://example.com/a"
    assert article.byline == "Wikipedia contributors"
    assert article.language == "en"
    assert article.excerpt is not None
    assert "Information retrieval is the task" in article.excerpt


def test_extract_falls_back_to_full_body_for_short_pages() -> None:
    html = (
        "<html><head><title>Short note</title></head><body>"
        "<div><p>Alpha beta gamma delta epsilon zeta eta theta iota kappa.</p>"
        "<p>Lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega.</p></div>"
        "</body></html>"
    )
    article = extract_article(html, "https://example.com/short")
    assert "Alpha beta" in article.text
    assert "omega" in article.text
    assert article.title == "Short note"


def test_extract_title_is_not_repeated_in_text(article_html: str) -> None:
    article = extract_article(article_html, "https://example.com/a")
    assert not article.text.startswith(article.title)


def test_extract_rejects_empty_document() -> None:
    with pytest.raises(ExtractionError):
        extract_article("", "https://example.com/empty")
    with pytest.raises(ExtractionError):
        extract_article("<html><body><script>x()</script></body></html>", "https://example.com/js")


def test_html_to_text_keeps_paragraphs() -> None:
    text = html_to_text("<div><p>First para.</p><p>Second <b>para</b>.</p></div>")
    assert text == "First para.\n\nSecond para."


def test_html_to_text_handles_plain_text_fragment() -> None:
    assert html_to_text("just text") == "just text"


def test_normalize_whitespace() -> None:
    assert normalize_whitespace("a\xa0\u2009b\r\n\n\n\nc  d") == "a b\n\nc d"


def test_is_thin_detects_js_only_pages(article_html: str) -> None:
    empty_shell = "<html><body><div id='root'></div><script src='/app.js'></script></body></html>"
    assert is_thin(empty_shell) is True
    assert is_thin(article_html) is False
    assert is_thin(article_html, min_chars=10_000) is True
