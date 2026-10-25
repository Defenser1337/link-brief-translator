"""LLM client against a mocked OpenAI-compatible endpoint (httpx2.MockTransport)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import pytest

httpx2 = pytest.importorskip("httpx2")

from lbt.errors import LLMError  # noqa: E402
from lbt.llm.client import ChatMessage, LLMClient  # noqa: E402

Handler = Callable[[httpx2.Request], Any]
URL = "http://llm.test/v1/chat/completions"


def payload(
    text: str | None = "hello",
    *,
    model: str = "test-model",
    prompt_tokens: int = 11,
    completion_tokens: int = 7,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def json_response(body: dict[str, Any], status_code: int = 200) -> httpx2.Response:
    return httpx2.Response(status_code, json=body)


def make_client(handler: Handler, sleeps: list[float] | None = None, **kwargs: Any) -> LLMClient:
    async def fake_sleep(seconds: float) -> None:
        if sleeps is not None:
            sleeps.append(seconds)

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return LLMClient(
        base_url="http://llm.test/v1",
        model="test-model",
        api_key="test-key",
        http_client=http,
        sleep=fake_sleep,
        **kwargs,
    )


async def test_successful_completion_and_usage() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return json_response(payload("summary text"))

    client = make_client(handler)
    result = await client.complete([ChatMessage.system("sys"), ChatMessage.user("article")])

    assert result.text == "summary text"
    assert result.usage.prompt_tokens == 11
    assert result.usage.completion_tokens == 7
    assert result.usage.total_tokens == 18
    assert result.usage.calls == 1
    assert result.finish_reason == "stop"
    assert client.total_usage == result.usage

    body = requests[0]
    assert body["model"] == "test-model"
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "article"},
    ]
    assert "response_format" not in body


async def test_json_mode_sets_response_format() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return json_response(payload('{"title": "t", "tldr": "s", "bullets": []}'))

    client = make_client(handler, temperature=0.1, default_max_tokens=100)
    result = await client.complete([ChatMessage.user("x")], json_mode=True, max_tokens=64)

    assert requests[0]["response_format"] == {"type": "json_object"}
    assert requests[0]["temperature"] == 0.1
    assert requests[0]["max_tokens"] == 64
    assert result.text.startswith("{")


async def test_usage_accumulates() -> None:
    client = make_client(lambda request: json_response(payload()))
    await client.complete([ChatMessage.user("a")])
    await client.complete([ChatMessage.user("b")])

    assert client.total_usage.calls == 2
    assert client.total_usage.total_tokens == 36

    client.reset_usage()
    assert client.total_usage.total_tokens == 0


async def test_transient_errors_are_retried() -> None:
    sleeps: list[float] = []
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return json_response({"error": {"message": "overloaded"}}, status_code=500)
        return json_response(payload("ok"))

    client = make_client(handler, sleeps=sleeps, max_retries=2)
    result = await client.complete([ChatMessage.user("x")])

    assert result.text == "ok"
    assert calls["n"] == 3
    assert sleeps == [0.5, 1.0]


async def test_permanent_http_error_is_not_retried() -> None:
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        return json_response({"error": {"message": "bad request"}}, status_code=400)

    client = make_client(handler, max_retries=3)
    with pytest.raises(LLMError, match="LLM request failed"):
        await client.complete([ChatMessage.user("x")])

    assert calls["n"] == 1


async def test_gives_up_after_retries() -> None:
    sleeps: list[float] = []
    client = make_client(
        lambda request: json_response({"error": {"message": "boom"}}, status_code=503),
        sleeps=sleeps,
        max_retries=1,
    )

    with pytest.raises(LLMError, match="after 2 attempts"):
        await client.complete([ChatMessage.user("x")])

    assert sleeps == [0.5]


async def test_empty_content_is_an_error() -> None:
    client = make_client(lambda request: json_response(payload(None)))
    with pytest.raises(LLMError, match="empty response"):
        await client.complete([ChatMessage.user("x")])


async def test_empty_message_list_is_rejected() -> None:
    client = make_client(lambda request: json_response(payload()))
    with pytest.raises(LLMError, match="empty message list"):
        await client.complete([])


async def test_concurrency_is_bounded() -> None:
    state = {"current": 0, "peak": 0}

    async def handler(request: httpx2.Request) -> httpx2.Response:
        state["current"] += 1
        state["peak"] = max(state["peak"], state["current"])
        await asyncio.sleep(0.02)
        state["current"] -= 1
        return json_response(payload())

    client = make_client(handler, max_concurrency=2)
    await asyncio.gather(*(client.complete([ChatMessage.user(str(i))]) for i in range(6)))

    assert state["peak"] == 2


def test_from_settings_uses_environment() -> None:
    client = LLMClient.from_settings(
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(lambda r: json_response({})))
    )
    assert client.model
    assert client.base_url.startswith("http")
