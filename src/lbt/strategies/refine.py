"""Iterative rolling summary over sequential chunks (refine)."""

from __future__ import annotations

from lbt.chunk.chunker import chunk_text
from lbt.errors import StrategyError
from lbt.llm.client import LLMClient
from lbt.llm.output import parse_summary
from lbt.llm.prompts import refine_messages, summarize_messages
from lbt.strategies.base import StrategyResult, SummarizeOptions


class RefineStrategy:
    """Feed chunks one by one, updating the summary after each step.

    Slower than map-reduce (calls are sequential because each step depends on the
    previous summary) but usually the highest-quality option for long texts.
    """

    name = "refine"

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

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
        first = await self._llm.complete(
            summarize_messages(
                chunks[0].text,
                language=options.language,
                max_bullets=options.max_bullets,
                focus=options.focus,
            ),
            max_tokens=options.max_output_tokens,
            json_mode=True,
        )
        usage = first.usage
        current = first.text
        if options.progress:
            options.progress("summarize", 1, len(chunks))

        for chunk in chunks[1:]:
            completion = await self._llm.complete(
                refine_messages(
                    current,
                    chunk.text,
                    language=options.language,
                    max_bullets=options.max_bullets,
                ),
                max_tokens=options.max_output_tokens,
                json_mode=True,
            )
            usage = usage + completion.usage
            current = completion.text
            if options.progress:
                options.progress("summarize", chunk.index + 1, len(chunks))

        return StrategyResult(
            summary=parse_summary(current, max_bullets=options.max_bullets),
            strategy=self.name,
            chunks=len(chunks),
            usage=usage,
        )
