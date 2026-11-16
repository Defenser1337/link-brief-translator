"""Chunk -> summarize chunks in parallel -> merge (map-reduce)."""

from __future__ import annotations

import asyncio

from lbt.chunk.chunker import Chunk, chunk_text, estimate_tokens
from lbt.errors import StrategyError
from lbt.llm.client import Completion, LLMClient
from lbt.llm.output import parse_summary
from lbt.llm.prompts import map_messages, merge_notes_messages, reduce_messages, summarize_messages
from lbt.strategies.base import StrategyResult, SummarizeOptions, sum_usage

#: Maximum number of merge levels, a guard against pathological inputs.
_MAX_LEVELS = 3


class MapReduceStrategy:
    """Summarize each chunk independently, then merge the notes.

    Chunk summarization runs concurrently (bounded by the LLM client's
    semaphore). If the merged notes are still too large, they are merged again
    level by level before the final JSON summary is produced.
    """

    name = "map-reduce"

    def __init__(self, llm: LLMClient, *, merge_batch_tokens: int = 3000) -> None:
        self._llm = llm
        self._merge_batch_tokens = merge_batch_tokens

    async def summarize(self, text: str, options: SummarizeOptions | None = None) -> StrategyResult:
        options = options or SummarizeOptions()
        if not text.strip():
            raise StrategyError("Cannot summarize an empty document")

        chunks = chunk_text(
            text, max_tokens=options.chunk_tokens, overlap_tokens=options.overlap_tokens
        )
        if not chunks:
            raise StrategyError("Document produced no chunks")

        if options.progress:
            options.progress("summarize", 0, len(chunks))

        # Very short documents do not benefit from a map phase.
        if len(chunks) == 1:
            completion = await self._llm.complete(
                summarize_messages(
                    chunks[0].text,
                    language=options.language,
                    max_bullets=options.max_bullets,
                    focus=options.focus,
                ),
                max_tokens=options.max_output_tokens,
                json_mode=True,
            )
            if options.progress:
                options.progress("summarize", 1, 1)
            return StrategyResult(
                summary=parse_summary(completion.text, max_bullets=options.max_bullets),
                strategy=self.name,
                chunks=1,
                usage=completion.usage,
            )

        completed = 0

        async def map_chunk(chunk: Chunk) -> Completion:
            nonlocal completed
            completion = await self._llm.complete(
                map_messages(
                    chunk.text, language=options.language, part=chunk.index + 1, total=len(chunks)
                ),
                max_tokens=options.max_output_tokens,
            )
            completed += 1
            if options.progress:
                options.progress("summarize", completed, len(chunks))
            return completion

        map_completions = await asyncio.gather(*(map_chunk(chunk) for chunk in chunks))
        if options.progress:
            options.progress("reduce", len(chunks), len(chunks))
        usage = sum_usage(completion.usage for completion in map_completions)
        partials: list[str] = [c.text for c in map_completions]

        level = 0
        while (
            len(partials) > 1
            and _total_tokens(partials) > self._merge_batch_tokens
            and level < _MAX_LEVELS
        ):
            batches = _batches(partials, self._merge_batch_tokens)
            merge_completions = await asyncio.gather(
                *(
                    self._llm.complete(
                        merge_notes_messages(batch, language=options.language),
                        max_tokens=options.max_output_tokens,
                    )
                    for batch in batches
                )
            )
            usage = usage + sum_usage(completion.usage for completion in merge_completions)
            partials = [c.text for c in merge_completions]
            level += 1

        if len(partials) > 1 and _total_tokens(partials) > self._merge_batch_tokens:
            raise StrategyError(
                "Merged notes still exceed the reduce budget after "
                f"{_MAX_LEVELS} merge levels; use refine or a model with a larger context"
            )

        final = await self._llm.complete(
            reduce_messages(
                partials,
                language=options.language,
                max_bullets=options.max_bullets,
            ),
            max_tokens=options.max_output_tokens,
            json_mode=True,
        )
        return StrategyResult(
            summary=parse_summary(final.text, max_bullets=options.max_bullets),
            strategy=self.name,
            chunks=len(chunks),
            usage=usage + final.usage,
            partials=tuple(partials),
        )


def _total_tokens(texts: list[str]) -> int:
    return sum(estimate_tokens(text) for text in texts)


def _batches(texts: list[str], max_tokens: int) -> list[list[str]]:
    """Group notes into batches that fit the merge prompt budget."""
    batches: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0
    for text in texts:
        tokens = estimate_tokens(text)
        if current and current_tokens + tokens > max_tokens:
            batches.append(current)
            current, current_tokens = [], 0
        current.append(text)
        current_tokens += tokens
    if current:
        batches.append(current)
    return batches
