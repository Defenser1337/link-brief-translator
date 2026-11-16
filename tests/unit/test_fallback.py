"""HTTP -> browser fallback chain."""

from __future__ import annotations

import pytest

from lbt.config import Settings
from lbt.errors import FetchError
from lbt.fetch import build_fetcher
from lbt.fetch.base import FetchResult
from lbt.fetch.browser_fetcher import PlaywrightFetcher
from lbt.fetch.fallback import FallbackFetcher

THIN = "<html><body><div id='root'></div></body></html>"
RICH = "<html><body><p>" + ("Substantive article text. " * 40) + "</p></body></html>"


class StubFetcher:
    def __init__(self, content: str, *, fail: bool = False, from_browser: bool = False) -> None:
        self.content = content
        self.fail = fail
        self.from_browser = from_browser
        self.calls: list[str] = []
        self.closed = False

    async def fetch(self, url: str) -> FetchResult:
        self.calls.append(url)
        if self.fail:
            raise FetchError("boom", url=url)
        return FetchResult(
            url=url, status_code=200, content=self.content, from_browser=self.from_browser
        )

    async def aclose(self) -> None:
        self.closed = True


async def test_uses_fallback_for_thin_pages() -> None:
    primary = StubFetcher(THIN)
    browser = StubFetcher(RICH, from_browser=True)
    result = await FallbackFetcher(primary, browser).fetch("https://ex.com/a")

    assert result.content == RICH
    assert result.from_browser is True
    assert browser.calls == ["https://ex.com/a"]


async def test_skips_fallback_for_rich_pages() -> None:
    primary = StubFetcher(RICH)
    browser = StubFetcher(RICH, from_browser=True)
    result = await FallbackFetcher(primary, browser).fetch("https://ex.com/a")

    assert result.from_browser is False
    assert browser.calls == []


async def test_without_fallback_returns_primary() -> None:
    primary = StubFetcher(THIN)
    result = await FallbackFetcher(primary).fetch("https://ex.com/a")
    assert result.content == THIN


async def test_fallback_failure_falls_back_to_primary() -> None:
    primary = StubFetcher(THIN)
    browser = StubFetcher(RICH, fail=True, from_browser=True)
    result = await FallbackFetcher(primary, browser).fetch("https://ex.com/a")
    assert result.content == THIN


async def test_aclose_closes_both_transports() -> None:
    primary = StubFetcher(RICH)
    browser = StubFetcher(RICH)
    fetcher = FallbackFetcher(primary, browser)
    await fetcher.aclose()

    assert primary.closed is True
    assert browser.closed is True


async def test_build_fetcher_without_playwright() -> None:
    fetcher = build_fetcher(Settings(_env_file=None, playwright_enabled=False))
    assert fetcher.fallback._fallback is None
    await fetcher.aclose()


async def test_build_fetcher_with_playwright_shares_robots_cache() -> None:
    fetcher = build_fetcher(Settings(_env_file=None, playwright_enabled=True))
    assert isinstance(fetcher.fallback._fallback, PlaywrightFetcher)
    assert fetcher.fallback._fallback._robots is fetcher.fallback._primary.robots
    await fetcher.aclose()


async def test_primary_errors_propagate() -> None:
    primary = StubFetcher(THIN, fail=True)
    with pytest.raises(FetchError):
        await FallbackFetcher(primary, StubFetcher(RICH)).fetch("https://ex.com/a")
