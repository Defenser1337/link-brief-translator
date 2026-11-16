"""Fetching: robots.txt, HTTP, JS fallback and article extraction."""

from __future__ import annotations

from lbt.config import Settings, get_settings
from lbt.fetch.base import Fetcher, FetchResult, TextFetcher
from lbt.fetch.browser_fetcher import PlaywrightFetcher
from lbt.fetch.extract import Article, extract_article, html_to_text, is_thin
from lbt.fetch.fallback import FallbackFetcher
from lbt.fetch.http_fetcher import HttpFetcher
from lbt.fetch.robots import RobotsChecker, RobotsPolicy, parse_robots
from lbt.fetch.youtube import YouTubeFetcher

__all__ = [
    "Article",
    "FallbackFetcher",
    "FetchResult",
    "Fetcher",
    "HttpFetcher",
    "PlaywrightFetcher",
    "RobotsChecker",
    "RobotsPolicy",
    "TextFetcher",
    "build_fetcher",
    "extract_article",
    "html_to_text",
    "is_thin",
    "parse_robots",
]


def build_fetcher(settings: Settings | None = None) -> YouTubeFetcher:
    """Build the HTTP fetcher (plus optional Playwright fallback) from settings."""
    settings = settings or get_settings()
    http_fetcher = HttpFetcher.from_settings(settings)
    # Both transports share one robots.txt cache, so the browser never bypasses it.
    browser = (
        PlaywrightFetcher(
            user_agent=settings.fetch_user_agent,
            timeout=settings.playwright_timeout_seconds,
            robots=http_fetcher.robots,
        )
        if settings.playwright_enabled
        else None
    )
    return YouTubeFetcher(FallbackFetcher(http_fetcher, browser), http_fetcher.robots)
