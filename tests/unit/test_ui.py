"""Streamlit UI helpers (the UI itself is a thin HTTP client)."""

from __future__ import annotations

import pytest

streamlit = pytest.importorskip("streamlit")
respx = pytest.importorskip("respx")
httpx = pytest.importorskip("httpx")

from lbt.ui.app import (  # noqa: E402
    api_timeout,
    api_url,
    fetch_health,
    summarize,
    summarize_payload,
)


def test_api_url_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LBT_API_URL", raising=False)
    assert api_url().startswith("http://")

    monkeypatch.setenv("LBT_API_URL", "http://api:8000/")
    assert api_url() == "http://api:8000"


def test_api_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LBT_API_TIMEOUT", "42")
    assert api_timeout() == 42.0
    monkeypatch.setenv("LBT_API_TIMEOUT", "not-a-number")
    assert api_timeout() > 0


def test_summarize_payload() -> None:
    payload = summarize_payload(
        "https://example.com/a",
        language="ru",
        strategy="map-reduce",
        max_bullets=5,
        target_language="de",
        translate_full_text=True,
        focus="",
        use_cache=False,
    )
    assert payload == {
        "url": "https://example.com/a",
        "language": "ru",
        "strategy": "map-reduce",
        "max_bullets": 5,
        "target_language": "de",
        "translate_full_text": True,
        "focus": None,
        "use_cache": False,
    }


def test_full_text_requires_target_language() -> None:
    payload = summarize_payload(
        "https://example.com/a",
        language="en",
        strategy="auto",
        max_bullets=7,
        target_language=None,
        translate_full_text=True,
        focus=None,
        use_cache=True,
    )
    assert payload["target_language"] is None
    assert payload["translate_full_text"] is False


def test_fetch_health() -> None:
    with respx.mock(assert_all_called=False) as router:
        router.get("http://api:8000/health").mock(
            return_value=httpx.Response(200, json={"status": "ok", "model": "m"})
        )
        assert fetch_health("http://api:8000") == {"status": "ok", "model": "m"}


def test_fetch_health_unreachable() -> None:
    with respx.mock(assert_all_called=False) as router:
        router.get("http://api:8000/health").mock(side_effect=httpx.ConnectError("nope"))
        assert fetch_health("http://api:8000") is None


def test_summarize_posts_payload() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post("http://api:8000/summarize").mock(
            return_value=httpx.Response(200, json={"summary": {"title": "T"}})
        )
        result = summarize("http://api:8000", {"url": "https://example.com/a"}, 10.0)

    assert result == {"summary": {"title": "T"}}
    assert route.called
