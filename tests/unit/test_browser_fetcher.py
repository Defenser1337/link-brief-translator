"""Playwright fallback: politeness and optional-dependency behaviour."""

from __future__ import annotations

import sys

import pytest

from lbt.config import Settings
from lbt.errors import FetchError, RobotsDisallowedError
from lbt.fetch.base import TextFetcher
from lbt.fetch.browser_fetcher import PlaywrightFetcher
from lbt.fetch.robots import RobotsChecker

UA = "lbt-test/0.1"


class StubTextFetcher(TextFetcher):
    def __init__(self, body: str) -> None:
        self.body = body

    async def fetch_text(self, url: str) -> str | None:
        return self.body


def make_checker(body: str) -> RobotsChecker:
    return RobotsChecker(StubTextFetcher(body), user_agent=UA)


async def test_robots_checked_before_launching_browser() -> None:
    fetcher = PlaywrightFetcher(user_agent=UA, robots=make_checker("User-agent: *\nDisallow: /x\n"))
    with pytest.raises(RobotsDisallowedError):
        await fetcher.fetch("https://ex.com/x")


async def test_missing_playwright_reports_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "playwright", None)
    fetcher = PlaywrightFetcher(user_agent=UA, robots=make_checker("User-agent: *\nAllow: /\n"))
    with pytest.raises(FetchError, match="Playwright is not installed"):
        await fetcher.fetch("https://ex.com/a")


async def test_aclose_closes_internal_robots_fetcher() -> None:
    fetcher = PlaywrightFetcher(user_agent=UA, respect_robots=False)
    assert fetcher._robots_helper is not None
    await fetcher.aclose()
    assert fetcher._robots_helper is None


def test_from_settings_builds_fetcher() -> None:
    fetcher = PlaywrightFetcher.from_settings(
        Settings(_env_file=None, fetch_user_agent=UA, respect_robots=False)
    )
    assert fetcher._robots.enabled is False
