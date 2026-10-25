"""CLI commands with a fake pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from lbt import cli
from lbt.cache import Cache
from lbt.errors import FetchError
from lbt.llm.client import Usage
from lbt.llm.output import parse_summary
from lbt.pipeline import FetchedArticle, SummarizeResult
from lbt.translate import TranslationResult

SUMMARY = parse_summary('{"title": "IR", "tldr": "About IR.", "bullets": ["b1", "b2"]}')
TRANSLATED = parse_summary('{"title": "ИП", "tldr": "О ИП.", "bullets": ["п1"]}')

runner = CliRunner()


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
        "elapsed_ms": 42.0,
    }
    payload.update(overrides)
    return SummarizeResult(**payload)


@dataclass
class FakePipeline:
    result: SummarizeResult = field(default_factory=make_result)
    error: Exception | None = None
    requests: list[Any] = field(default_factory=list)
    translate_calls: list[tuple[str, str]] = field(default_factory=list)
    closed: bool = False

    async def summarize(self, request: Any) -> SummarizeResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.result

    async def get_article(self, url: str, *, use_cache: bool = True) -> FetchedArticle:
        if self.error is not None:
            raise self.error
        return FetchedArticle(
            url=url,
            final_url=url,
            title="Information retrieval",
            text="Body text.",
        )

    async def translate_text(self, text: str, *, target_language: str) -> TranslationResult:
        self.translate_calls.append((text, target_language))
        return TranslationResult(text="Перевод", target_language=target_language, usage=Usage())

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _quiet_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep structlog output out of the captured CLI output."""
    from lbt.config import get_settings

    monkeypatch.setenv("LOG_LEVEL", "CRITICAL")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def fake_pipeline(monkeypatch: pytest.MonkeyPatch) -> FakePipeline:
    fake = FakePipeline()
    monkeypatch.setattr(cli, "_build_pipeline", lambda: fake)
    return fake


def test_summarize_renders_summary(fake_pipeline: FakePipeline) -> None:
    result = runner.invoke(cli.app, ["summarize", "https://example.com/article"])

    assert result.exit_code == 0
    assert "IR" in result.output
    assert "About IR." in result.output
    assert "- b1" in result.output.replace("  - b1", "- b1")
    assert fake_pipeline.closed is True
    request = fake_pipeline.requests[0]
    assert request.url == "https://example.com/article"
    assert request.strategy == "auto"
    assert request.use_cache is True


def test_summarize_options_are_forwarded(fake_pipeline: FakePipeline) -> None:
    result = runner.invoke(
        cli.app,
        [
            "summarize",
            "https://example.com/article",
            "--lang",
            "ru",
            "--to",
            "de",
            "--strategy",
            "refine",
            "--max-bullets",
            "4",
            "--focus",
            "history",
            "--full-text",
            "--no-cache",
        ],
    )

    assert result.exit_code == 0
    request = fake_pipeline.requests[0]
    assert request.language == "ru"
    assert request.target_language == "de"
    assert request.strategy == "refine"
    assert request.max_bullets == 4
    assert request.focus == "history"
    assert request.translate_full_text is True
    assert request.use_cache is False


def test_summarize_json_output(fake_pipeline: FakePipeline) -> None:
    fake_pipeline.result = make_result(
        target_language="ru", translated_summary=TRANSLATED, translated_text="Полный текст"
    )
    result = runner.invoke(cli.app, ["summarize", "https://example.com/article", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["summary"]["title"] == "IR"
    assert payload["translated_summary"]["title"] == "ИП"
    assert payload["translated_text"] == "Полный текст"
    assert payload["usage"]["total_tokens"] == 15
    assert payload["cached"] == {"article": False, "summary": False, "translation": False}


def test_summarize_renders_translation(fake_pipeline: FakePipeline) -> None:
    fake_pipeline.result = make_result(
        target_language="ru", translated_summary=TRANSLATED, translated_text="Полный текст"
    )
    result = runner.invoke(cli.app, ["summarize", "https://example.com/article"])

    assert result.exit_code == 0
    assert "translation (ru)" in result.output
    assert "ИП" in result.output
    assert "Полный текст" in result.output


def test_summarize_marks_cached_results(fake_pipeline: FakePipeline) -> None:
    fake_pipeline.result = make_result(
        article_from_cache=True, summary_from_cache=True, translation_from_cache=True
    )
    result = runner.invoke(cli.app, ["summarize", "https://example.com/article"])
    assert "served from cache" in result.output


def test_summarize_reports_errors(fake_pipeline: FakePipeline) -> None:
    fake_pipeline.error = FetchError("network down", url="https://example.com")
    result = runner.invoke(cli.app, ["summarize", "https://example.com/article"])

    assert result.exit_code == 1
    assert "network down" in result.output


def test_article_command(fake_pipeline: FakePipeline) -> None:
    result = runner.invoke(cli.app, ["article", "https://example.com/article", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["title"] == "Information retrieval"
    assert payload["text"] == "Body text."


def test_article_command_renders_text(fake_pipeline: FakePipeline) -> None:
    result = runner.invoke(cli.app, ["article", "https://example.com/article"])

    assert result.exit_code == 0
    assert "Information retrieval" in result.output
    assert "Body text." in result.output


def test_translate_command(fake_pipeline: FakePipeline) -> None:
    result = runner.invoke(cli.app, ["translate", "Hello", "--to", "ru", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["text"] == "Перевод"
    assert payload["target_language"] == "ru"
    assert fake_pipeline.translate_calls == [("Hello", "ru")]


def test_translate_reads_stdin(fake_pipeline: FakePipeline) -> None:
    result = runner.invoke(cli.app, ["translate", "--to", "de"], input="Hallo\n")
    assert result.exit_code == 0
    assert fake_pipeline.translate_calls == [("Hallo\n", "de")]


def test_translate_rejects_empty_input(fake_pipeline: FakePipeline) -> None:
    result = runner.invoke(cli.app, ["translate", "--to", "en"], input="   \n")
    assert result.exit_code == 1
    assert "No text" in result.output


def test_cache_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lbt.config import get_settings

    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    get_settings.cache_clear()
    try:

        async def seed() -> None:
            async with Cache.from_settings(get_settings()) as cache:
                await cache.set("demo", "value")

        import asyncio

        asyncio.run(seed())

        stats = runner.invoke(cli.app, ["cache", "stats", "--json"])
        assert stats.exit_code == 0
        assert json.loads(stats.output)["entries"] == 1

        cleared = runner.invoke(cli.app, ["cache", "clear", "--yes"])
        assert cleared.exit_code == 0
        assert "cache cleared" in cleared.output

        after = runner.invoke(cli.app, ["cache", "stats", "--json"])
        assert json.loads(after.output)["entries"] == 0

        confirmed = runner.invoke(cli.app, ["cache", "clear"], input="y\n")
        assert confirmed.exit_code == 0

        aborted = runner.invoke(cli.app, ["cache", "clear"], input="n\n")
        assert aborted.exit_code != 0
    finally:
        get_settings.cache_clear()


def test_serve_starts_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr("uvicorn.run", lambda target, **kwargs: calls.append((target, kwargs)))

    result = runner.invoke(cli.app, ["serve", "--host", "127.0.0.2", "--port", "9000", "--reload"])

    assert result.exit_code == 0
    assert calls == [("lbt.api.app:app", {"host": "127.0.0.2", "port": 9000, "reload": True})]


def test_version_command() -> None:
    result = runner.invoke(cli.app, ["version"])
    assert result.exit_code == 0
    assert "lbt 0.1.0" in result.output
