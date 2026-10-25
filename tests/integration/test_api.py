"""FastAPI endpoints with an injected fake pipeline."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lbt.api.app import create_app
from lbt.cache import Cache
from lbt.config import Settings
from lbt.errors import ExtractionError, FetchError, LLMError, RobotsDisallowedError, StrategyError
from lbt.llm.client import Usage
from lbt.llm.output import parse_summary
from lbt.pipeline import FetchedArticle, SummarizeRequest, SummarizeResult
from lbt.translate import TranslationResult

SUMMARY = parse_summary('{"title": "IR", "tldr": "About IR.", "bullets": ["b1", "b2"]}')
TRANSLATED = parse_summary('{"title": "ИП", "tldr": "О ИП.", "bullets": ["п1"]}')


def make_result(**overrides: Any) -> SummarizeResult:
    payload: dict[str, Any] = {
        "url": "https://example.com/article",
        "final_url": "https://example.com/article",
        "title": "Information retrieval",
        "language": "en",
        "strategy": "single-shot",
        "summary": SUMMARY,
        "chunks": 1,
        "usage": Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, calls=1),
        "elapsed_ms": 12.5,
    }
    payload.update(overrides)
    return SummarizeResult(**payload)


def make_article(**overrides: Any) -> FetchedArticle:
    payload: dict[str, Any] = {
        "url": "https://example.com/article",
        "final_url": "https://example.com/article",
        "title": "Information retrieval",
        "text": "Body text.",
    }
    payload.update(overrides)
    return FetchedArticle(**payload)


@dataclass
class FakeLLMInfo:
    model: str = "fake-model"
    base_url: str = "http://llm.test/v1"


@dataclass
class FakePipeline:
    result: SummarizeResult = field(default_factory=make_result)
    article: FetchedArticle = field(default_factory=make_article)
    error: Exception | None = None
    cache: Cache | None = None
    llm: FakeLLMInfo = field(default_factory=FakeLLMInfo)
    requests: list[SummarizeRequest] = field(default_factory=list)
    closed: bool = False

    async def summarize(self, request: SummarizeRequest) -> SummarizeResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.result

    async def get_article(self, url: str, *, use_cache: bool = True) -> FetchedArticle:
        if self.error is not None:
            raise self.error
        return self.article

    async def translate_text(self, text: str, *, target_language: str) -> TranslationResult:
        if self.error is not None:
            raise self.error
        return TranslationResult(
            text=f"[{target_language}] {text}",
            target_language=target_language,
            usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5, calls=1),
        )

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def pipeline() -> FakePipeline:
    store = Cache(":memory:")
    fake = FakePipeline(cache=store)
    yield fake
    asyncio.run(store.aclose())


@pytest.fixture
def client(pipeline: FakePipeline) -> TestClient:
    settings = Settings(_env_file=None, log_level="CRITICAL")
    app = create_app(settings=settings, pipeline_factory=lambda: pipeline)  # type: ignore[arg-type]
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model"] == "fake-model"
    assert "map-reduce" in body["strategies"]
    assert body["cache_enabled"] is True
    assert response.headers["x-request-id"]


def test_summarize_maps_result(client: TestClient, pipeline: FakePipeline) -> None:
    response = client.post(
        "/summarize",
        json={
            "url": "https://example.com/article#intro",
            "language": "ru",
            "strategy": "map-reduce",
            "max_bullets": 3,
            "target_language": "de",
            "translate_full_text": True,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"] == {"title": "IR", "tldr": "About IR.", "bullets": ["b1", "b2"]}
    assert body["usage"]["total_tokens"] == 15
    assert body["strategy"] == "single-shot"
    assert body["summary_cached"] is False

    request = pipeline.requests[0]
    assert request.url == "https://example.com/article"
    assert request.language == "ru"
    assert request.strategy == "map-reduce"
    assert request.max_bullets == 3
    assert request.target_language == "de"
    assert request.translate_full_text is True


def test_summarize_includes_translation(client: TestClient, pipeline: FakePipeline) -> None:
    pipeline.result = make_result(
        target_language="ru", translated_summary=TRANSLATED, translated_text="Перевод"
    )
    response = client.post("/summarize", json={"url": "https://example.com/a"})

    assert response.status_code == 200
    body = response.json()
    assert body["target_language"] == "ru"
    assert body["translated_summary"]["title"] == "ИП"
    assert body["translated_text"] == "Перевод"


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (FetchError("boom", url="https://x", status_code=500), 502),
        (RobotsDisallowedError("blocked", url="https://x"), 403),
        (ExtractionError("nothing"), 422),
        (StrategyError("too long"), 422),
        (LLMError("model down"), 503),
        (ValueError("Unknown strategy 'x'"), 400),
    ],
)
def test_error_mapping(pipeline: FakePipeline, error: Exception, status_code: int) -> None:
    pipeline.error = error
    app = create_app(
        settings=Settings(_env_file=None, log_level="CRITICAL"),
        pipeline_factory=lambda: pipeline,  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        response = client.post("/summarize", json={"url": "https://example.com/a"})

    assert response.status_code == status_code
    assert response.json()["error"] == type(error).__name__


def test_invalid_url_is_rejected_by_validation(client: TestClient) -> None:
    response = client.post("/summarize", json={"url": "ftp://example.com/file"})
    assert response.status_code == 422


def test_invalid_payload_is_rejected(client: TestClient) -> None:
    assert client.post("/summarize", json={"url": "https://example.com"}).status_code == 200
    assert (
        client.post("/summarize", json={"url": "https://example.com", "max_bullets": 0}).status_code
        == 422
    )
    assert (
        client.post("/summarize", json={"url": "https://example.com", "unknown": True}).status_code
        == 422
    )


def test_article_endpoint(client: TestClient) -> None:
    response = client.get("/article", params={"url": "https://example.com/article"})
    assert response.status_code == 200
    body = response.json()
    assert body["title"] == "Information retrieval"
    assert body["text"] == "Body text."
    assert body["from_cache"] is False


def test_translate_endpoint(client: TestClient) -> None:
    response = client.post("/translate", json={"text": "Hello", "target_language": "ru"})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "[ru] Hello"
    assert body["usage"]["total_tokens"] == 5


def test_cache_endpoints(client: TestClient, pipeline: FakePipeline) -> None:
    assert pipeline.cache is not None
    asyncio.run(pipeline.cache.set("demo", "value"))

    stats = client.get("/cache/stats")
    assert stats.status_code == 200
    assert stats.json()["entries"] == 1

    entry = client.get("/cache/demo")
    assert entry.status_code == 200
    assert entry.json()["value"] == "value"

    assert client.get("/cache/missing").status_code == 404
    assert client.delete("/cache").status_code == 204
    assert client.get("/cache/stats").json()["entries"] == 0


def test_cache_disabled(pipeline: FakePipeline) -> None:
    pipeline.cache = None
    app = create_app(
        settings=Settings(_env_file=None, log_level="CRITICAL"),
        pipeline_factory=lambda: pipeline,  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        assert client.get("/cache/stats").status_code == 503
        assert client.delete("/cache").status_code == 503


def test_pipeline_is_closed_on_shutdown(pipeline: FakePipeline) -> None:
    app = create_app(
        settings=Settings(_env_file=None, log_level="CRITICAL"),
        pipeline_factory=lambda: pipeline,  # type: ignore[arg-type]
    )
    with TestClient(app):
        pass
    assert pipeline.closed is True


def test_correlation_id_is_propagated(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "trace-42"})
    assert response.headers["x-request-id"] == "trace-42"
