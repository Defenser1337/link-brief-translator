"""Summarization strategies against a scripted LLM."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from lbt.chunk import chunk_text
from lbt.errors import StrategyError
from lbt.llm.client import ChatMessage, Completion, Usage
from lbt.strategies import (
    MapReduceStrategy,
    RefineStrategy,
    SingleShotStrategy,
    SummarizeOptions,
    create_strategy,
    select_strategy_name,
)

JSON_SUMMARY = '{"title": "Retrieval", "tldr": "About retrieval.", "bullets": ["b1", "b2"]}'
NOTES = "- fact one\n- fact two"


class FakeLLM:
    """Duck-typed stand-in for :class:`lbt.llm.client.LLMClient`."""

    def __init__(self, handler: Callable[[list[ChatMessage], dict[str, Any]], str] | None = None):
        self.calls: list[dict[str, Any]] = []
        self._handler = handler or (lambda messages, kwargs: JSON_SUMMARY)

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> Completion:
        self.calls.append({"messages": list(messages), "json_mode": json_mode})
        text = self._handler(list(messages), {"json_mode": json_mode, "max_tokens": max_tokens})
        return Completion(
            text=text,
            model="fake",
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, calls=1),
        )


def long_text(sentences: int = 120) -> str:
    return " ".join(f"Sentence number {i} explains retrieval ranking." for i in range(sentences))


async def test_single_shot_summarizes() -> None:
    llm = FakeLLM()
    result = await SingleShotStrategy(llm).summarize(  # type: ignore[arg-type]
        "A short article about information retrieval.", SummarizeOptions(language="ru")
    )

    assert result.strategy == "single-shot"
    assert result.chunks == 1
    assert result.summary.title == "Retrieval"
    assert result.summary.bullets == ("b1", "b2")
    assert result.usage.calls == 1
    assert llm.calls[0]["json_mode"] is True
    assert "Russian" in llm.calls[0]["messages"][0].content


async def test_strategy_enforces_max_bullets() -> None:
    many = '{"title": "T", "tldr": "D", "bullets": ["a", "b", "c", "d", "e"]}'
    llm = FakeLLM(lambda messages, kwargs: many)
    result = await SingleShotStrategy(llm).summarize(  # type: ignore[arg-type]
        "A short article.", SummarizeOptions(max_bullets=2)
    )

    assert result.summary.bullets == ("a", "b")
    assert '"bullets": ["a", "b"]' in result.summary.raw


async def test_single_shot_rejects_empty_and_long_documents() -> None:
    strategy = SingleShotStrategy(FakeLLM())  # type: ignore[arg-type]
    with pytest.raises(StrategyError, match="empty"):
        await strategy.summarize("   ")
    with pytest.raises(StrategyError, match="too long"):
        await strategy.summarize(long_text(2000))


async def test_map_reduce_calls_map_for_each_chunk_then_reduces() -> None:
    text = long_text()
    options = SummarizeOptions(chunk_tokens=100, overlap_tokens=0)
    expected_chunks = len(chunk_text(text, max_tokens=100, overlap_tokens=0))

    def handler(messages: list[ChatMessage], kwargs: dict[str, Any]) -> str:
        return JSON_SUMMARY if kwargs["json_mode"] else NOTES

    llm = FakeLLM(handler)
    result = await MapReduceStrategy(llm).summarize(text, options)  # type: ignore[arg-type]

    assert result.strategy == "map-reduce"
    assert result.chunks == expected_chunks
    assert len(result.partials) == expected_chunks
    assert result.summary.title == "Retrieval"
    assert len(llm.calls) == expected_chunks + 1
    assert result.usage.calls == expected_chunks + 1
    assert sum(call["json_mode"] for call in llm.calls) == 1  # only the final reduce


async def test_map_reduce_short_document_skips_map_phase() -> None:
    llm = FakeLLM()
    result = await MapReduceStrategy(llm).summarize(  # type: ignore[arg-type]
        "One short paragraph about retrieval.", SummarizeOptions(chunk_tokens=500)
    )

    assert result.chunks == 1
    assert result.usage.calls == 1
    assert result.summary.tldr == "About retrieval."


async def test_map_reduce_merges_notes_in_multiple_levels() -> None:
    text = long_text()

    def handler(messages: list[ChatMessage], kwargs: dict[str, Any]) -> str:
        return JSON_SUMMARY if kwargs["json_mode"] else NOTES

    llm = FakeLLM(handler)
    strategy = MapReduceStrategy(llm, merge_batch_tokens=20)  # type: ignore[arg-type]
    result = await strategy.summarize(text, SummarizeOptions(chunk_tokens=50, overlap_tokens=0))

    assert result.summary.title == "Retrieval"
    # map calls + at least one merge level + final reduce
    assert len(llm.calls) > result.chunks + 1


async def test_map_reduce_rejects_unmergeable_notes() -> None:
    def handler(messages: list[ChatMessage], kwargs: dict[str, Any]) -> str:
        return JSON_SUMMARY if kwargs["json_mode"] else NOTES

    strategy = MapReduceStrategy(FakeLLM(handler), merge_batch_tokens=1)  # type: ignore[arg-type]
    with pytest.raises(StrategyError, match="reduce budget"):
        await strategy.summarize(long_text(), SummarizeOptions(chunk_tokens=50, overlap_tokens=0))


async def test_map_reduce_empty_document() -> None:
    with pytest.raises(StrategyError):
        await MapReduceStrategy(FakeLLM()).summarize("\n\n")  # type: ignore[arg-type]


async def test_refine_updates_summary_sequentially() -> None:
    counter = {"n": 0}

    def handler(messages: list[ChatMessage], kwargs: dict[str, Any]) -> str:
        counter["n"] += 1
        return f'{{"title": "Step {counter["n"]}", "tldr": "t", "bullets": []}}'

    text = long_text()
    options = SummarizeOptions(chunk_tokens=100, overlap_tokens=0)
    expected_chunks = len(chunk_text(text, max_tokens=100, overlap_tokens=0))

    llm = FakeLLM(handler)
    result = await RefineStrategy(llm).summarize(text, options)  # type: ignore[arg-type]

    assert result.strategy == "refine"
    assert result.chunks == expected_chunks
    assert len(llm.calls) == expected_chunks
    assert result.summary.title == f"Step {expected_chunks}"
    assert result.usage.calls == expected_chunks
    # The second call must include the summary produced by the first one.
    assert "Step 1" in llm.calls[1]["messages"][1].content


async def test_refine_short_document() -> None:
    llm = FakeLLM()
    result = await RefineStrategy(llm).summarize(  # type: ignore[arg-type]
        "Short text about retrieval.", SummarizeOptions(chunk_tokens=500)
    )
    assert result.chunks == 1
    assert result.summary.title == "Retrieval"


async def test_refine_empty_document() -> None:
    with pytest.raises(StrategyError):
        await RefineStrategy(FakeLLM()).summarize("")  # type: ignore[arg-type]


def test_select_strategy_auto() -> None:
    assert select_strategy_name("short text") == "single-shot"
    assert select_strategy_name(long_text(2000)) == "map-reduce"
    assert select_strategy_name("short text", requested="refine") == "refine"
    assert select_strategy_name("short text", requested="single_shot") == "single-shot"


def test_unknown_strategy_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown strategy"):
        select_strategy_name("text", requested="magic")
    with pytest.raises(ValueError, match="Unknown strategy"):
        create_strategy("magic", FakeLLM())  # type: ignore[arg-type]


def test_create_strategy_returns_implementations() -> None:
    llm = FakeLLM()
    assert isinstance(create_strategy("single-shot", llm), SingleShotStrategy)  # type: ignore[arg-type]
    assert isinstance(create_strategy("map-reduce", llm), MapReduceStrategy)  # type: ignore[arg-type]
    assert isinstance(create_strategy("refine", llm), RefineStrategy)  # type: ignore[arg-type]
