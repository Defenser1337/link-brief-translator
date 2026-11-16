"""Summarization strategy interface and shared types."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from lbt.chunk.chunker import DEFAULT_MAX_TOKENS, DEFAULT_OVERLAP_TOKENS
from lbt.llm.client import Usage
from lbt.llm.output import Summary


@dataclass(frozen=True, slots=True)
class SummarizeOptions:
    """Per-request knobs shared by every strategy."""

    language: str = "en"
    max_bullets: int = 7
    max_output_tokens: int = 512
    chunk_tokens: int = DEFAULT_MAX_TOKENS
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS
    focus: str | None = None
    progress: Callable[[str, int, int], None] | None = None


@dataclass(frozen=True, slots=True)
class StrategyResult:
    """Outcome of a summarization strategy."""

    summary: Summary
    strategy: str
    chunks: int
    usage: Usage
    partials: tuple[str, ...] = field(default_factory=tuple)


def sum_usage(usages: Iterable[Usage]) -> Usage:
    """Add up the token usage of several completions."""
    total = Usage()
    for usage in usages:
        total = total + usage
    return total


@runtime_checkable
class SummarizationStrategy(Protocol):
    """One way of turning a long text into a summary."""

    name: str

    async def summarize(self, text: str, options: SummarizeOptions | None = None) -> StrategyResult:
        """Summarize ``text``."""
        ...
