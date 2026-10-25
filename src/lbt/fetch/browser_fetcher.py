"""Playwright-based fallback for JavaScript-rendered pages.

Browsers are expensive (memory, startup time) and optional, so this fetcher is
only used when the plain HTTP result looks empty and ``PLAYWRIGHT_ENABLED`` is
set. robots.txt is still enforced — using a browser does not bypass politeness
rules.
"""

from __future__ import annotations

from typing import Final

from lbt.config import Settings, get_settings
from lbt.errors import FetchError
from lbt.fetch.base import FetchResult
from lbt.fetch.http_fetcher import HttpFetcher
from lbt.fetch.robots import RobotsChecker
from lbt.logging import get_logger
from lbt.urls import normalize_url

logger = get_logger(__name__)

_HTML_CONTENT_TYPE: Final = "text/html"


class PlaywrightFetcher:
    """Render a URL in headless Chromium and return the resulting DOM."""

    def __init__(
        self,
        *,
        user_agent: str | None = None,
        timeout: float = 30.0,
        robots: RobotsChecker | None = None,
        respect_robots: bool = True,
        robots_ttl_seconds: int = 3600,
    ) -> None:
        self._user_agent = user_agent or get_settings().fetch_user_agent
        self._timeout = timeout
        self._robots_helper: HttpFetcher | None = None
        if robots is None:
            # robots.txt itself is fetched over plain HTTP, never with a browser.
            self._robots_helper = HttpFetcher(
                user_agent=self._user_agent,
                respect_robots=False,
                robots_ttl_seconds=robots_ttl_seconds,
            )
            robots = RobotsChecker(
                self._robots_helper,
                user_agent=self._user_agent,
                ttl_seconds=robots_ttl_seconds,
                enabled=respect_robots,
            )
        self._robots = robots

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> PlaywrightFetcher:
        settings = settings or get_settings()
        return cls(
            user_agent=settings.fetch_user_agent,
            timeout=settings.playwright_timeout_seconds,
            respect_robots=settings.respect_robots,
            robots_ttl_seconds=settings.robots_cache_ttl_seconds,
        )

    async def aclose(self) -> None:
        if self._robots_helper is not None:
            await self._robots_helper.aclose()
            self._robots_helper = None

    async def __aenter__(self) -> PlaywrightFetcher:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def fetch(self, url: str) -> FetchResult:
        """Render ``url`` in headless Chromium and return the page HTML."""
        url = normalize_url(url)
        await self._robots.check(url)

        try:
            from playwright.async_api import Error as PlaywrightError
            from playwright.async_api import TimeoutError as PlaywrightTimeoutError
            from playwright.async_api import async_playwright
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise FetchError(
                "Playwright is not installed; install it or disable the JS fallback",
                url=url,
            ) from exc

        timeout_ms = int(self._timeout * 1000)
        try:
            async with async_playwright() as playwright:
                browser = await playwright.chromium.launch(headless=True)
                try:
                    context = await browser.new_context(
                        user_agent=self._user_agent,
                        java_script_enabled=True,
                    )
                    page = await context.new_page()
                    response = await page.goto(
                        url, wait_until="domcontentloaded", timeout=timeout_ms
                    )
                    try:
                        # Give XHR/fetch-driven content a chance to appear.
                        await page.wait_for_load_state(
                            "networkidle", timeout=min(timeout_ms, 10_000)
                        )
                    except PlaywrightTimeoutError:
                        logger.debug("fetch.browser_networkidle_timeout", url=url)
                    status = response.status if response is not None else 200
                    final_url = page.url or url
                    html = await page.content()
                finally:
                    await browser.close()
        except PlaywrightTimeoutError as exc:
            logger.warning("fetch.browser_timeout", url=url, timeout_s=self._timeout)
            raise FetchError(f"Browser timed out on {url}", url=url) from exc
        except PlaywrightError as exc:
            logger.warning("fetch.browser_error", url=url, error=str(exc))
            raise FetchError(f"Browser failed on {url}: {exc}", url=url) from exc

        if status >= 400:
            raise FetchError(f"HTTP {status} for {url}", url=url, status_code=status)

        logger.info("fetch.browser_done", url=url, final_url=final_url, status=status)
        return FetchResult(
            url=final_url,
            status_code=status,
            content=html,
            content_type=_HTML_CONTENT_TYPE,
            from_browser=True,
        )
