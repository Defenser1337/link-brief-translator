"""Domain errors shared across layers.

The API layer maps these onto HTTP status codes, the CLI onto exit codes, so the
rest of the codebase can raise semantic errors instead of handling HTTP directly.
"""

from __future__ import annotations


class LbtError(Exception):
    """Base class for every application-level error."""


class InvalidUrlError(LbtError, ValueError):
    """The supplied URL is not a valid absolute http(s) URL."""


class FetchError(LbtError):
    """Fetching the page failed (network error, bad status, unsupported content)."""

    def __init__(self, message: str, *, url: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.url = url
        self.status_code = status_code


class RobotsDisallowedError(FetchError):
    """The site's robots.txt forbids fetching this URL."""


class ExtractionError(LbtError):
    """No meaningful article text could be extracted from the page."""


class LLMError(LbtError):
    """The model endpoint failed or returned an unusable response."""


class StrategyError(LbtError):
    """A summarization strategy cannot process the given input."""
