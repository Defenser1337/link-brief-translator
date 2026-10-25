"""Summarization strategies and the strategy factory."""

from __future__ import annotations

from lbt.chunk.chunker import DEFAULT_MAX_TOKENS, estimate_tokens
from lbt.llm.client import LLMClient
from lbt.strategies.base import StrategyResult, SummarizationStrategy, SummarizeOptions
from lbt.strategies.map_reduce import MapReduceStrategy
from lbt.strategies.refine import RefineStrategy
from lbt.strategies.single_shot import SingleShotStrategy

__all__ = [
    "AUTO",
    "STRATEGY_NAMES",
    "MapReduceStrategy",
    "RefineStrategy",
    "SingleShotStrategy",
    "StrategyResult",
    "SummarizationStrategy",
    "SummarizeOptions",
    "create_strategy",
    "select_strategy_name",
]

AUTO = "auto"
STRATEGY_NAMES: tuple[str, ...] = ("single-shot", "map-reduce", "refine")

_ALIASES = {
    "single": "single-shot",
    "single_shot": "single-shot",
    "singleshot": "single-shot",
    "map_reduce": "map-reduce",
    "mapreduce": "map-reduce",
    "map": "map-reduce",
}


def _normalize(name: str) -> str:
    normalized = name.strip().lower()
    return _ALIASES.get(normalized, normalized)


def create_strategy(name: str, llm: LLMClient) -> SummarizationStrategy:
    """Instantiate the strategy called ``name``."""
    normalized = _normalize(name)
    if normalized == "single-shot":
        return SingleShotStrategy(llm)
    if normalized == "map-reduce":
        return MapReduceStrategy(llm)
    if normalized == "refine":
        return RefineStrategy(llm)
    raise ValueError(f"Unknown strategy {name!r}; choose one of {', '.join(STRATEGY_NAMES)}")


def select_strategy_name(
    text: str,
    *,
    requested: str = AUTO,
    single_shot_limit: int = DEFAULT_MAX_TOKENS,
) -> str:
    """Resolve ``auto`` to a concrete strategy based on document size.

    Documents that fit into a single chunk are summarized in one shot; anything
    larger goes through map-reduce (parallel chunks, much faster on CPU).
    """
    normalized = _normalize(requested)
    if normalized != AUTO:
        if normalized not in STRATEGY_NAMES:
            choices = ", ".join((*STRATEGY_NAMES, AUTO))
            raise ValueError(f"Unknown strategy {requested!r}; choose one of {choices}")
        return normalized
    return "single-shot" if estimate_tokens(text) <= single_shot_limit else "map-reduce"
