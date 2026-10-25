"""Fetcher abstraction: what the pipeline needs from the outside world."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class FetchResult:
    """A successfully fetched document."""

    url: str
    """Final URL after redirects."""

    status_code: int
    content: str
    """Decoded response body (HTML or plain text)."""

    content_type: str = "text/html"
    from_browser: bool = False
    """True when the body came from the JS-rendering fallback."""
    headers: dict[str, str] = field(default_factory=dict, compare=False)


@runtime_checkable
class Fetcher(Protocol):
    """Anything able to turn a URL into a :class:`FetchResult`."""

    async def fetch(self, url: str) -> FetchResult:
        """Fetch ``url`` or raise :class:`lbt.errors.FetchError`."""
        ...


@runtime_checkable
class TextFetcher(Protocol):
    """Minimal fetcher used by the robots.txt cache (text-only, no recursion)."""

    async def fetch_text(self, url: str) -> str | None:
        """Return the body of ``url`` or ``None`` when it does not exist."""
        ...
