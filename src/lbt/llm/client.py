"""Thin wrapper around the OpenAI-compatible ``/v1/chat/completions`` API.

Every model call in the application goes through this client, which centralises:

* endpoint/model configuration (from the environment, never hardcoded);
* bounded concurrency (a local model must not be flooded);
* retries with exponential backoff for transient failures;
* token accounting and structured logs (duration, tokens, correlation id).

Works unchanged with Ollama, llama.cpp (``llama-server``), vLLM or cloud APIs.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import openai
from openai.types.chat import ChatCompletionMessageParam

from lbt.config import Settings, get_settings
from lbt.errors import LLMError
from lbt.logging import get_logger

logger = get_logger(__name__)

Role = Literal["system", "user", "assistant"]

_BACKOFF_BASE_SECONDS = 0.5
_BACKOFF_MAX_SECONDS = 8.0
_TRANSIENT_ERRORS: tuple[type[Exception], ...] = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.RateLimitError,
    openai.InternalServerError,
)


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One message of a chat completion request."""

    role: Role
    content: str

    @classmethod
    def system(cls, content: str) -> ChatMessage:
        return cls("system", content)

    @classmethod
    def user(cls, content: str) -> ChatMessage:
        return cls("user", content)

    @classmethod
    def assistant(cls, content: str) -> ChatMessage:
        return cls("assistant", content)

    def as_param(self) -> ChatCompletionMessageParam:
        """Convert to the SDK's typed-dict form."""
        if self.role == "system":
            return {"role": "system", "content": self.content}
        if self.role == "assistant":
            return {"role": "assistant", "content": self.content}
        return {"role": "user", "content": self.content}


@dataclass(frozen=True, slots=True)
class Usage:
    """Token usage of one or more completions."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            calls=self.calls + other.calls,
        )


@dataclass(frozen=True, slots=True)
class Completion:
    """Result of a single chat completion."""

    text: str
    model: str
    usage: Usage
    finish_reason: str | None = None
    latency_ms: float = 0.0


@dataclass(slots=True)
class _Accountant:
    """Mutable process-wide token counter."""

    total: Usage = field(default_factory=Usage)

    def add(self, usage: Usage) -> None:
        self.total = self.total + usage


class LLMClient:
    """Async client for an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        max_concurrency: int = 4,
        temperature: float = 0.2,
        default_max_tokens: int = 512,
        client: openai.AsyncOpenAI | None = None,
        # Passed straight to the SDK; its HTTP client type is version-specific.
        http_client: Any | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        settings = get_settings()
        self._base_url = base_url or settings.llm_base_url
        self._model = model or settings.llm_model
        self._timeout = timeout
        self._max_retries = max(0, max_retries)
        self._temperature = temperature
        self._default_max_tokens = default_max_tokens
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._sleep = sleep or asyncio.sleep
        self._clock = clock
        self._accountant = _Accountant()
        self._owns_client = client is None
        self._client = client or openai.AsyncOpenAI(
            base_url=self._base_url,
            api_key=api_key or settings.llm_api_key,
            timeout=timeout,
            max_retries=0,  # retries are handled (and logged) here
            http_client=http_client,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        http_client: Any | None = None,
    ) -> LLMClient:
        """Build a client from the environment."""
        settings = settings or get_settings()
        return cls(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            max_concurrency=settings.max_concurrency,
            http_client=http_client,
        )

    # --- properties ------------------------------------------------------
    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def total_usage(self) -> Usage:
        """Tokens consumed by this client instance so far."""
        return self._accountant.total

    def reset_usage(self) -> None:
        self._accountant.total = Usage()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.close()

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    # --- public API ------------------------------------------------------
    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> Completion:
        """Run one chat completion, retrying transient failures."""
        if not messages:
            raise LLMError("Cannot call the model with an empty message list")

        params = [message.as_param() for message in messages]
        temperature = self._temperature if temperature is None else temperature
        max_tokens = max_tokens or self._default_max_tokens

        async with self._semaphore:
            return await self._complete_with_retries(params, temperature, max_tokens, json_mode)

    async def _complete_with_retries(
        self,
        params: list[ChatCompletionMessageParam],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> Completion:
        attempts = self._max_retries + 1
        last_error = "unknown error"
        for attempt in range(attempts):
            started = self._clock()
            try:
                return await self._call(params, temperature, max_tokens, json_mode, started)
            except _TRANSIENT_ERRORS as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            except openai.OpenAIError as exc:
                logger.error("llm.error", model=self._model, error=str(exc))
                raise LLMError(f"LLM request failed: {exc}") from exc

            if attempt + 1 < attempts:
                backoff = min(_BACKOFF_BASE_SECONDS * (2**attempt), _BACKOFF_MAX_SECONDS)
                logger.warning(
                    "llm.retry",
                    model=self._model,
                    attempt=attempt + 1,
                    error=last_error,
                    sleep=backoff,
                )
                await self._sleep(backoff)

        logger.error("llm.failed", model=self._model, attempts=attempts, error=last_error)
        raise LLMError(f"LLM request failed after {attempts} attempts: {last_error}")

    async def _call(
        self,
        params: list[ChatCompletionMessageParam],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        started: float,
    ) -> Completion:
        response_format: Any = {"type": "json_object"} if json_mode else openai.NOT_GIVEN
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=params,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )

        choice = response.choices[0] if response.choices else None
        text = (choice.message.content or "").strip() if choice is not None else ""
        raw_usage = response.usage
        usage = Usage(
            prompt_tokens=raw_usage.prompt_tokens if raw_usage else 0,
            completion_tokens=raw_usage.completion_tokens if raw_usage else 0,
            total_tokens=raw_usage.total_tokens if raw_usage else 0,
            calls=1,
        )
        self._accountant.add(usage)
        latency_ms = round((self._clock() - started) * 1000, 1)
        finish_reason = choice.finish_reason if choice is not None else None

        logger.info(
            "llm.complete",
            model=response.model or self._model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            duration_ms=latency_ms,
            finish_reason=finish_reason,
        )

        if not text:
            raise LLMError("LLM returned an empty response")

        return Completion(
            text=text,
            model=response.model or self._model,
            usage=usage,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
        )
