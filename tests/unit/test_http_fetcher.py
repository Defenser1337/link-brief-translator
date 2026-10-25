"""HTTP fetcher: robots enforcement, retries, limits and decoding."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

from lbt.config import Settings
from lbt.errors import FetchError, InvalidUrlError, RobotsDisallowedError
from lbt.fetch.http_fetcher import HttpFetcher

UA = "lbt-test/0.1"
HTML = "<html><body><p>Hello world</p></body></html>"


def make_fetcher(sleeps: list[float], **kwargs: Any) -> HttpFetcher:
    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    return HttpFetcher(user_agent=UA, sleep=fake_sleep, **kwargs)


def mock_robots(router: respx.MockRouter, body: str | None) -> None:
    response = httpx.Response(200, text=body) if body is not None else httpx.Response(404)
    router.get("https://ex.com/robots.txt").mock(return_value=response)


async def test_fetch_success() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, "User-agent: *\nAllow: /\n")
        router.get("https://ex.com/a").mock(
            return_value=httpx.Response(
                200, text=HTML, headers={"content-type": "text/html; charset=utf-8"}
            )
        )

        async with make_fetcher(sleeps) as fetcher:
            result = await fetcher.fetch("https://ex.com/a")

    assert result.content == HTML
    assert result.url == "https://ex.com/a"
    assert result.status_code == 200
    assert result.content_type == "text/html"
    assert result.from_browser is False


async def test_robots_disallow_blocks_request() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, "User-agent: *\nDisallow: /secret\n")
        page = router.get("https://ex.com/secret").mock(return_value=httpx.Response(200, text=HTML))

        async with make_fetcher(sleeps) as fetcher:
            with pytest.raises(RobotsDisallowedError):
                await fetcher.fetch("https://ex.com/secret")

    assert page.called is False


async def test_robots_can_be_disabled() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        robots = router.get("https://ex.com/robots.txt").mock(
            return_value=httpx.Response(200, text="User-agent: *\nDisallow: /\n")
        )
        router.get("https://ex.com/a").mock(return_value=httpx.Response(200, text=HTML))

        async with make_fetcher(sleeps, respect_robots=False) as fetcher:
            result = await fetcher.fetch("https://ex.com/a")

    assert result.status_code == 200
    assert robots.called is False


async def test_retries_transient_failures() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, None)
        route = router.get("https://ex.com/a").mock(
            side_effect=[
                httpx.Response(503),
                httpx.Response(429),
                httpx.Response(200, text=HTML),
            ]
        )

        async with make_fetcher(sleeps, max_retries=2) as fetcher:
            result = await fetcher.fetch("https://ex.com/a")

    assert result.content == HTML
    assert route.call_count == 3
    assert sleeps == [0.5, 1.0]


async def test_gives_up_after_retries() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, None)
        route = router.get("https://ex.com/down").mock(return_value=httpx.Response(500))

        async with make_fetcher(sleeps, max_retries=1) as fetcher:
            with pytest.raises(FetchError) as excinfo:
                await fetcher.fetch("https://ex.com/down")

    assert route.call_count == 2
    assert "HTTP 500" in str(excinfo.value)


async def test_network_errors_are_retried_then_raised() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, None)
        router.get("https://ex.com/a").mock(side_effect=httpx.ConnectTimeout("boom"))

        async with make_fetcher(sleeps, max_retries=1) as fetcher:
            with pytest.raises(FetchError):
                await fetcher.fetch("https://ex.com/a")

    assert len(sleeps) == 1


async def test_http_error_status_is_not_retried() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, None)
        route = router.get("https://ex.com/missing").mock(return_value=httpx.Response(404))

        async with make_fetcher(sleeps, max_retries=3) as fetcher:
            with pytest.raises(FetchError) as excinfo:
                await fetcher.fetch("https://ex.com/missing")

    assert excinfo.value.status_code == 404
    assert route.call_count == 1


async def test_rejects_binary_content() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, None)
        router.get("https://ex.com/file.pdf").mock(
            return_value=httpx.Response(
                200, content=b"%PDF-1.7", headers={"content-type": "application/pdf"}
            )
        )

        async with make_fetcher(sleeps) as fetcher:
            with pytest.raises(FetchError, match="Unsupported content type"):
                await fetcher.fetch("https://ex.com/file.pdf")


async def test_rejects_oversized_response() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, None)
        router.get("https://ex.com/big").mock(return_value=httpx.Response(200, text="x" * 5000))

        async with make_fetcher(sleeps, max_bytes=100) as fetcher:
            with pytest.raises(FetchError, match="larger than"):
                await fetcher.fetch("https://ex.com/big")


async def test_follows_redirects_and_reports_final_url() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, None)
        router.get("https://ex.com/old").mock(
            return_value=httpx.Response(302, headers={"location": "https://ex.com/new"})
        )
        router.get("https://ex.com/new").mock(return_value=httpx.Response(200, text=HTML))

        async with make_fetcher(sleeps) as fetcher:
            result = await fetcher.fetch("https://ex.com/old")

    assert result.url == "https://ex.com/new"
    assert result.content == HTML


async def test_decodes_declared_charset() -> None:
    sleeps: list[float] = []
    body = "<html><body><p>Привет, мир</p></body></html>".encode("cp1251")
    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, None)
        router.get("https://ex.com/ru").mock(
            return_value=httpx.Response(
                200, content=body, headers={"content-type": "text/html; charset=windows-1251"}
            )
        )

        async with make_fetcher(sleeps) as fetcher:
            result = await fetcher.fetch("https://ex.com/ru")

    assert "Привет, мир" in result.content


async def test_crawl_delay_is_honoured() -> None:
    sleeps: list[float] = []
    now = [100.0]

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, "User-agent: *\nAllow: /\nCrawl-delay: 2\n")
        router.get("https://ex.com/a").mock(return_value=httpx.Response(200, text=HTML))
        router.get("https://ex.com/b").mock(return_value=httpx.Response(200, text=HTML))

        async with HttpFetcher(user_agent=UA, sleep=fake_sleep, clock=lambda: now[0]) as fetcher:
            await fetcher.fetch("https://ex.com/a")
            await fetcher.fetch("https://ex.com/b")

    assert sleeps == [2.0]


async def test_invalid_url_is_rejected_before_network() -> None:
    sleeps: list[float] = []
    async with make_fetcher(sleeps) as fetcher:
        with pytest.raises(InvalidUrlError):
            await fetcher.fetch("file:///etc/passwd")
    assert sleeps == []


async def test_fetch_text_returns_none_for_404() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        router.get("https://ex.com/robots.txt").mock(return_value=httpx.Response(404))
        async with make_fetcher(sleeps) as fetcher:
            assert await fetcher.fetch_text("https://ex.com/robots.txt") is None


async def test_unknown_charset_falls_back_to_utf8() -> None:
    sleeps: list[float] = []
    with respx.mock(assert_all_called=False) as router:
        mock_robots(router, None)
        router.get("https://ex.com/odd").mock(
            return_value=httpx.Response(
                200,
                content="<html>naïve</html>".encode(),
                headers={"content-type": "text/html; charset=not-a-real-charset"},
            )
        )

        async with make_fetcher(sleeps) as fetcher:
            result = await fetcher.fetch("https://ex.com/odd")

    assert "naïve" in result.content


async def test_injected_client_is_not_closed() -> None:
    sleeps: list[float] = []
    client = httpx.AsyncClient()
    fetcher = make_fetcher(sleeps, client=client)
    await fetcher.aclose()
    assert client.is_closed is False
    await client.aclose()


async def test_from_settings_uses_environment_values() -> None:
    settings = Settings(
        _env_file=None,
        fetch_timeout_seconds=3.0,
        fetch_max_retries=0,
        respect_robots=False,
    )
    fetcher = HttpFetcher.from_settings(settings)
    assert fetcher.user_agent == settings.fetch_user_agent
    assert fetcher.robots.enabled is False
    await fetcher.aclose()
