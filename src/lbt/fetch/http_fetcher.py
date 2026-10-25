"""Async HTTP fetcher (httpx) with robots.txt compliance, retries and size limits."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final

import httpx

from lbt.config import Settings, get_settings
from lbt.errors import FetchError
from lbt.fetch.base import FetchResult
from lbt.fetch.robots import RobotsChecker, RobotsPolicy
from lbt.logging import get_logger
from lbt.urls import normalize_url, origin_of

logger = get_logger(__name__)

_ACCEPT: Final = "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5"
_TEXT_CONTENT_TYPES: Final = frozenset({"text/html", "application/xhtml+xml", "text/plain"})
_RETRYABLE_STATUS: Final = frozenset({408, 425, 429, 500, 502, 503, 504})
_BACKOFF_BASE_SECONDS: Final = 0.5
_BACKOFF_MAX_SECONDS: Final = 8.0


@dataclass(frozen=True, slots=True)
class RawResponse:
    """Decoded HTTP response, before extraction."""

    url: str
    status_code: int
    text: str
    content_type: str
    headers: dict[str, str]


class _RetryableStatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"retryable HTTP status {status_code}")
        self.status_code = status_code


class HttpFetcher:
    """Plain HTTP(S) fetcher with polite defaults.

    * checks ``robots.txt`` (can be disabled via settings) and honours
      ``Crawl-delay`` per origin;
    * retries transient failures (timeouts, connection errors, 429/5xx) with
      exponential backoff;
    * refuses non-text responses and bodies larger than ``max_bytes``.
    """

    def __init__(
        self,
        *,
        user_agent: str | None = None,
        timeout: float = 20.0,
        max_retries: int = 2,
        max_bytes: int = 10 * 1024 * 1024,
        respect_robots: bool = True,
        robots: RobotsChecker | None = None,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        robots_ttl_seconds: int = 3600,
    ) -> None:
        self._user_agent = user_agent or HttpFetcher.default_user_agent()
        self._timeout = timeout
        self._max_retries = max(0, max_retries)
        self._max_bytes = max_bytes
        self._sleep = sleep or asyncio.sleep
        self._clock = clock
        self._robots = robots or RobotsChecker(
            self,
            user_agent=self._user_agent,
            ttl_seconds=robots_ttl_seconds,
            enabled=respect_robots,
            clock=clock,
        )
        self._client = client
        self._owns_client = client is None
        self._last_request_at: dict[str, float] = {}

    @staticmethod
    def default_user_agent() -> str:
        return get_settings().fetch_user_agent

    # --- lifecycle -------------------------------------------------------
    @property
    def user_agent(self) -> str:
        return self._user_agent

    @property
    def robots(self) -> RobotsChecker:
        return self._robots

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                follow_redirects=True,
                max_redirects=10,
                timeout=httpx.Timeout(self._timeout),
                headers={"User-Agent": self._user_agent, "Accept": _ACCEPT},
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> HttpFetcher:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> HttpFetcher:
        """Build a fetcher configured from the environment."""
        settings = settings or get_settings()
        return cls(
            user_agent=settings.fetch_user_agent,
            timeout=settings.fetch_timeout_seconds,
            max_retries=settings.fetch_max_retries,
            max_bytes=settings.fetch_max_bytes,
            respect_robots=settings.respect_robots,
            robots_ttl_seconds=settings.robots_cache_ttl_seconds,
        )

    # --- public API ------------------------------------------------------
    async def fetch(self, url: str) -> FetchResult:
        """Fetch and decode a page, enforcing robots.txt and size limits."""
        url = normalize_url(url)
        policy = await self._robots.check(url) if self._robots.enabled else RobotsPolicy()
        await self._throttle(url, policy)

        started = self._clock()
        raw = await self._request(url)
        logger.info(
            "fetch.done",
            url=url,
            final_url=raw.url,
            status=raw.status_code,
            bytes=len(raw.text),
            duration_ms=round((self._clock() - started) * 1000, 1),
        )
        return FetchResult(
            url=raw.url,
            status_code=raw.status_code,
            content=raw.text,
            content_type=raw.content_type or "text/html",
            headers=raw.headers,
        )

    async def fetch_text(self, url: str) -> str | None:
        """Fetch a text resource; ``None`` for 404 (used for robots.txt)."""
        try:
            raw = await self._request(normalize_url(url))
        except FetchError as exc:
            if exc.status_code == 404:
                return None
            raise
        return raw.text

    # --- internals -------------------------------------------------------
    async def _throttle(self, url: str, policy: RobotsPolicy) -> None:
        delay = policy.crawl_delay
        if not delay:
            return
        origin = origin_of(url)
        last = self._last_request_at.get(origin)
        if last is not None:
            remaining = delay - (self._clock() - last)
            if remaining > 0:
                logger.debug("fetch.crawl_delay", origin=origin, seconds=round(remaining, 2))
                await self._sleep(remaining)
        self._last_request_at[origin] = self._clock()

    async def _request(self, url: str) -> RawResponse:
        attempts = self._max_retries + 1
        last_error: str = "unknown error"
        for attempt in range(attempts):
            try:
                return await self._get(url)
            except _RetryableStatusError as exc:
                last_error = f"HTTP {exc.status_code} (transient)"
            except httpx.TimeoutException as exc:
                last_error = f"timeout: {exc}"
            except httpx.TransportError as exc:
                last_error = f"transport error: {exc}"

            if attempt + 1 < attempts:
                backoff = min(_BACKOFF_BASE_SECONDS * (2**attempt), _BACKOFF_MAX_SECONDS)
                logger.warning(
                    "fetch.retry", url=url, attempt=attempt + 1, error=last_error, sleep=backoff
                )
                await self._sleep(backoff)

        logger.error("fetch.failed", url=url, attempts=attempts, error=last_error)
        raise FetchError(f"Failed to fetch {url}: {last_error}", url=url)

    async def _get(self, url: str) -> RawResponse:
        client = self._get_client()
        async with client.stream("GET", url) as response:
            status = response.status_code
            if status in _RETRYABLE_STATUS:
                raise _RetryableStatusError(status)
            if status >= 400:
                raise FetchError(
                    f"HTTP {status} for {url}", url=str(response.url), status_code=status
                )

            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type and content_type not in _TEXT_CONTENT_TYPES:
                raise FetchError(
                    f"Unsupported content type {content_type!r} for {url}",
                    url=str(response.url),
                    status_code=status,
                )

            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > self._max_bytes:
                    raise FetchError(
                        f"Response larger than {self._max_bytes} bytes for {url}",
                        url=str(response.url),
                        status_code=status,
                    )

            encoding = response.charset_encoding or "utf-8"
            try:
                text = bytes(body).decode(encoding, errors="replace")
            except LookupError:
                text = bytes(body).decode("utf-8", errors="replace")

            return RawResponse(
                url=str(response.url),
                status_code=status,
                text=text,
                content_type=content_type,
                headers=dict(response.headers.items()),
            )
