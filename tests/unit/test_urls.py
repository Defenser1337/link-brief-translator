"""URL normalization and validation."""

import pytest

from lbt.errors import InvalidUrlError
from lbt.urls import normalize_url, origin_of


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://example.com", "https://example.com/"),
        ("https://example.com/a", "https://example.com/a"),
        ("HTTP://Example.COM/Path?q=1#frag", "http://example.com/Path?q=1"),
        ("  https://example.com/a  ", "https://example.com/a"),
        ("https://example.com:443/a", "https://example.com/a"),
        ("https://example.com:8443/a", "https://example.com:8443/a"),
        ("http://example.com:80/", "http://example.com/"),
        ("https://user:pw@example.com/a", "https://user:pw@example.com/a"),
        ("http://[::1]:8080/a", "http://[::1]:8080/a"),
    ],
)
def test_normalize_url(raw: str, expected: str) -> None:
    assert normalize_url(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "example.com", "ftp://example.com", "file:///etc/passwd", "javascript:alert(1)"],
)
def test_normalize_url_rejects_invalid(raw: str) -> None:
    with pytest.raises(InvalidUrlError):
        normalize_url(raw)


def test_origin_of() -> None:
    assert origin_of("https://example.com:8443/path?x=1") == "https://example.com:8443"
    assert origin_of("http://Example.com") == "http://example.com"
    assert origin_of("http://[::1]:8080/path") == "http://[::1]:8080"


def test_normalize_url_rejects_missing_host() -> None:
    with pytest.raises(InvalidUrlError):
        normalize_url("http:///path")
