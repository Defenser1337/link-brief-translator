"""End-to-end pipeline with a fake fetcher, scripted LLM and a real SQLite cache."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from lbt.cache import Cache
from lbt.errors import ExtractionError, FetchError
from lbt.fetch.base import FetchResult
from lbt.llm.client import ChatMessage, Completion, Usage
from lbt.pipeline import Pipeline, SummarizeRequest

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
_OPEN_CACHES: list[Cache] = []
SUMMARY_JSON = '{"title": "Information retrieval", "tldr": "About IR.", "bullets": ["b1"]}'
TRANSLATED_JSON = '{"title": "Информационный поиск", "tldr": "Об ИП.", "bullets": ["п1"]}'
TRANSLATED_TEXT = "Переведённый текст статьи."
NOTES = "- fact one\n- fact two"


class FakeFetcher:
    def __init__(self, html: str, *, fail: bool = False) -> None:
        self.html = html
        self.fail = fail
        self.calls: list[str] = []
        self.closed = False

    async def fetch(self, url: str) -> FetchResult:
        self.calls.append(url)
        if self.fail:
            raise FetchError("network down", url=url)
        return FetchResult(url=url, status_code=200, content=self.html)

    async def aclose(self) -> None:
        self.closed = True


class FakeLLM:
    def __init__(self, handler: Callable[[list[ChatMessage], dict[str, Any]], str]) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> Completion:
        self.calls.append({"messages": list(messages), "json_mode": json_mode})
        result = self.handler(list(messages), {"json_mode": json_mode})
        if inspect.isawaitable(result):
            result = await result
        return Completion(
            text=result,
            model="fake",
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, calls=1),
        )

    async def aclose(self) -> None:
        self.closed = True


def default_handler(messages: list[ChatMessage], kwargs: dict[str, Any]) -> str:
    system = messages[0].content.lower()
    user = messages[1].content
    if "translator" in system:
        # Summaries arrive as JSON, full-text translations as plain text.
        return TRANSLATED_JSON if user.strip().startswith("<text>\n{") else TRANSLATED_TEXT
    return SUMMARY_JSON if kwargs["json_mode"] else NOTES


@pytest.fixture(scope="module")
def article_html() -> str:
    return (FIXTURES / "article.html").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
async def _close_caches() -> None:
    yield
    while _OPEN_CACHES:
        await _OPEN_CACHES.pop().aclose()


def make_pipeline(
    tmp_path: Path,
    article_html: str,
    *,
    handler: Callable[[list[ChatMessage], dict[str, Any]], str] = default_handler,
    cache: bool = True,
) -> tuple[Pipeline, FakeFetcher, FakeLLM]:
    fetcher = FakeFetcher(article_html)
    llm = FakeLLM(handler)
    store = Cache(tmp_path / "cache.sqlite3") if cache else None
    if store is not None:
        _OPEN_CACHES.append(store)
    return Pipeline(fetcher=fetcher, llm=llm, cache=store), fetcher, llm  # type: ignore[arg-type]


async def test_summarize_end_to_end(tmp_path: Path, article_html: str) -> None:
    pipeline, fetcher, llm = make_pipeline(tmp_path, article_html)

    result = await pipeline.summarize(
        SummarizeRequest(url="https://example.com/article#fragment", language="en")
    )

    assert result.url == "https://example.com/article"
    assert result.strategy == "single-shot"
    assert result.summary.title == "Information retrieval"
    assert result.summary.bullets == ("b1",)
    assert result.chunks == 1
    assert result.from_cache is False
    assert result.usage.calls == 1
    assert len(fetcher.calls) == 1
    assert result.elapsed_ms >= 0

    await pipeline.aclose()
    assert fetcher.closed and llm.closed


async def test_second_request_is_served_from_cache(tmp_path: Path, article_html: str) -> None:
    pipeline, fetcher, llm = make_pipeline(tmp_path, article_html)
    request = SummarizeRequest(url="https://example.com/article")

    first = await pipeline.summarize(request)
    calls_after_first = len(llm.calls)
    second = await pipeline.summarize(request)

    assert first.summary_from_cache is False
    assert second.summary_from_cache is True
    assert second.article_from_cache is True
    assert second.usage.total_tokens == 0
    assert len(fetcher.calls) == 1
    assert len(llm.calls) == calls_after_first


async def test_use_cache_false_bypasses_cache(tmp_path: Path, article_html: str) -> None:
    pipeline, fetcher, llm = make_pipeline(tmp_path, article_html)
    request = SummarizeRequest(url="https://example.com/article", use_cache=False)

    await pipeline.summarize(request)
    await pipeline.summarize(request)

    assert len(fetcher.calls) == 2
    assert len(llm.calls) == 2
    assert pipeline.cache is not None
    assert await pipeline.cache.count() == 0


async def test_cache_profile_changes_all_levels(tmp_path: Path, article_html: str) -> None:
    store = Cache(tmp_path / "cache.sqlite3")
    _OPEN_CACHES.append(store)
    fetcher_a = FakeFetcher(article_html)
    llm_a = FakeLLM(default_handler)
    pipeline_a = Pipeline(  # type: ignore[arg-type]
        fetcher=fetcher_a, llm=llm_a, cache=store, cache_profile="model-a"
    )
    fetcher_b = FakeFetcher(article_html)
    llm_b = FakeLLM(default_handler)
    pipeline_b = Pipeline(  # type: ignore[arg-type]
        fetcher=fetcher_b, llm=llm_b, cache=store, cache_profile="model-b"
    )

    first = await pipeline_a.summarize(SummarizeRequest(url="https://example.com/article"))
    second = await pipeline_b.summarize(SummarizeRequest(url="https://example.com/article"))

    assert first.summary_from_cache is False
    assert second.article_from_cache is True
    assert second.summary_from_cache is False
    assert len(fetcher_a.calls) == 1
    assert len(fetcher_b.calls) == 0
    assert len(llm_a.calls) == 1
    assert len(llm_b.calls) == 1


async def test_summary_cache_is_content_addressed(tmp_path: Path, article_html: str) -> None:
    pipeline, _, llm = make_pipeline(tmp_path, article_html)

    first = await pipeline.summarize(SummarizeRequest(url="https://example.com/a"))
    second = await pipeline.summarize(SummarizeRequest(url="https://mirror.example.com/copy"))

    assert first.summary_from_cache is False
    assert second.summary_from_cache is True
    assert len(llm.calls) == 1


async def test_translation_of_summary(tmp_path: Path, article_html: str) -> None:
    pipeline, _, llm = make_pipeline(tmp_path, article_html)
    request = SummarizeRequest(url="https://example.com/article", target_language="ru")

    result = await pipeline.summarize(request)

    assert result.target_language == "ru"
    assert result.translated_summary is not None
    assert result.translated_summary.title == "Информационный поиск"
    assert result.usage.calls == 2

    cached = await pipeline.summarize(request)
    assert cached.translation_from_cache is True
    assert cached.usage.calls == 0
    assert len(llm.calls) == 2


async def test_translation_of_full_text(tmp_path: Path, article_html: str) -> None:
    pipeline, _, _ = make_pipeline(tmp_path, article_html)
    request = SummarizeRequest(
        url="https://example.com/article",
        target_language="ru",
        translate_full_text=True,
    )

    result = await pipeline.summarize(request)

    assert result.translated_text == TRANSLATED_TEXT


async def test_progress_reports_summary_and_translation_chunks(
    tmp_path: Path, article_html: str
) -> None:
    pipeline, _, _ = make_pipeline(tmp_path, article_html)
    events: list[tuple[str, int, int]] = []

    await pipeline.summarize(
        SummarizeRequest(
            url="https://example.com/article",
            target_language="ru",
            progress=lambda *event: events.append(event),
        )
    )

    assert events[0] == ("fetch", 0, 0)
    assert ("summarize", 1, 1) in events
    assert ("translate", 1, 1) in events
    assert events[-1] == ("translate", 1, 1)


async def test_long_article_uses_map_reduce(tmp_path: Path) -> None:
    paragraphs = "".join(
        f"<p>Sentence {i} explains how retrieval systems rank documents by relevance.</p>"
        for i in range(80)
    )
    html = f"<html><body><article>{paragraphs}</article></body></html>"
    pipeline, _, llm = make_pipeline(tmp_path, html)

    result = await pipeline.summarize(SummarizeRequest(url="https://example.com/long"))

    assert result.strategy == "map-reduce"
    assert result.chunks > 1
    assert result.summary.title == "Information retrieval"
    assert len(llm.calls) == result.chunks + 1


async def test_explicit_strategy_is_respected(tmp_path: Path, article_html: str) -> None:
    pipeline, _, _ = make_pipeline(tmp_path, article_html)
    result = await pipeline.summarize(
        SummarizeRequest(url="https://example.com/article", strategy="refine")
    )
    assert result.strategy == "refine"


async def test_unknown_strategy_raises(tmp_path: Path, article_html: str) -> None:
    pipeline, _, _ = make_pipeline(tmp_path, article_html)
    with pytest.raises(ValueError, match="Unknown strategy"):
        await pipeline.summarize(
            SummarizeRequest(url="https://example.com/article", strategy="nope")
        )


async def test_get_article_is_cached(tmp_path: Path, article_html: str) -> None:
    pipeline, fetcher, _ = make_pipeline(tmp_path, article_html)

    first = await pipeline.get_article("https://example.com/article")
    second = await pipeline.get_article("https://example.com/article")

    assert first.from_cache is False
    assert second.from_cache is True
    assert second.text == first.text
    assert second.title == first.title
    assert len(fetcher.calls) == 1
    assert first.token_estimate > 0


async def test_pipeline_without_cache(tmp_path: Path, article_html: str) -> None:
    pipeline, _, llm = make_pipeline(tmp_path, article_html, cache=False)
    result = await pipeline.summarize(SummarizeRequest(url="https://example.com/article"))
    assert result.from_cache is False
    assert len(llm.calls) == 1


async def test_extraction_failure(tmp_path: Path) -> None:
    pipeline, _, _ = make_pipeline(tmp_path, "<html><body><script>x()</script></body></html>")
    with pytest.raises(ExtractionError):
        await pipeline.get_article("https://example.com/js")


async def test_fetch_failure_propagates(tmp_path: Path, article_html: str) -> None:
    pipeline, fetcher, _ = make_pipeline(tmp_path, article_html)
    fetcher.fail = True
    with pytest.raises(FetchError):
        await pipeline.summarize(SummarizeRequest(url="https://example.com/article"))


async def test_concurrent_requests_all_complete(tmp_path: Path, article_html: str) -> None:
    async def slow_handler(messages: list[ChatMessage], kwargs: dict[str, Any]) -> str:
        await asyncio.sleep(0.01)
        return default_handler(messages, kwargs)

    store = Cache(tmp_path / "cache.sqlite3")
    _OPEN_CACHES.append(store)
    fetcher = FakeFetcher(article_html)
    llm = FakeLLM(slow_handler)
    pipeline = Pipeline(fetcher=fetcher, llm=llm, cache=store)  # type: ignore[arg-type]

    results = await asyncio.gather(
        *(pipeline.summarize(SummarizeRequest(url="https://example.com/article")) for _ in range(3))
    )
    assert all(result.summary.title == "Information retrieval" for result in results)
