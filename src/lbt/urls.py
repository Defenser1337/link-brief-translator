"""URL validation and normalization helpers."""

from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit

from lbt.errors import InvalidUrlError

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_DEFAULT_PORTS = {"http": 80, "https": 443}


def normalize_url(url: str) -> str:
    """Return a canonical form of ``url`` suitable for pre-request equality.

    The fragment is dropped and the scheme/host are lower-cased, so
    ``HTTP://Example.com/a#b`` and ``http://example.com/a`` are the same request.
    Raises :class:`InvalidUrlError` for anything that is not an absolute http(s)
    URL, which also keeps non-web schemes (``file:``, ``javascript:``) away from
    the fetcher.
    """
    candidate = url.strip()
    if not candidate:
        raise InvalidUrlError("URL must not be empty")

    parts = urlsplit(candidate)
    scheme = parts.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise InvalidUrlError(f"Unsupported URL scheme: {parts.scheme or '<none>'!r}")
    if not parts.hostname:
        raise InvalidUrlError(f"URL has no host: {url!r}")

    host = parts.hostname.lower()
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    port = parts.port
    netloc = host if port in (None, _DEFAULT_PORTS[scheme]) else f"{host}:{port}"
    if parts.username or parts.password:
        userinfo = parts.username or ""
        if parts.password:
            userinfo = f"{userinfo}:{parts.password}"
        netloc = f"{userinfo}@{netloc}"

    return urlunsplit((scheme, netloc, parts.path or "/", parts.query, ""))


def origin_of(url: str) -> str:
    """Return ``scheme://host[:port]`` for a normalized or raw URL."""
    parts = urlsplit(normalize_url(url))
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))
