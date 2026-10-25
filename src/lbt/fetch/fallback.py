"""Thin-page detection and the HTTP -> browser fallback chain."""

from __future__ import annotations

from lbt.errors import FetchError
from lbt.fetch.base import Fetcher, FetchResult
from lbt.fetch.extract import MIN_ARTICLE_CHARS, is_thin
from lbt.logging import get_logger

logger = get_logger(__name__)


class FallbackFetcher:
    """Fetch over HTTP and re-fetch in a browser only when the result is thin.

    The fast path stays fast; the expensive JS renderer is used only for pages
    that look empty without JavaScript. If the fallback fails, the original
    result is returned so the pipeline can still try to extract something.
    """

    def __init__(
        self,
        primary: Fetcher,
        fallback: Fetcher | None = None,
        *,
        min_chars: int = MIN_ARTICLE_CHARS,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._min_chars = min_chars

    async def fetch(self, url: str) -> FetchResult:
        result = await self._primary.fetch(url)
        if self._fallback is None or not is_thin(result.content, min_chars=self._min_chars):
            return result

        logger.info("fetch.js_fallback", url=result.url, min_chars=self._min_chars)
        try:
            rendered = await self._fallback.fetch(result.url)
        except FetchError as exc:
            logger.warning("fetch.js_fallback_failed", url=result.url, error=str(exc))
            return result

        logger.info("fetch.js_fallback_done", url=result.url, bytes=len(rendered.content))
        return rendered

    async def aclose(self) -> None:
        """Close both transports when they own network resources."""
        for fetcher in (self._primary, self._fallback):
            close = getattr(fetcher, "aclose", None)
            if close is not None:
                await close()
