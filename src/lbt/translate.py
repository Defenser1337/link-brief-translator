"""Translation orchestration.

Translation uses the same LLM endpoint as summarization. The summary is
translated as a whole JSON document (so title, tldr and bullets stay consistent)
and re-parsed into a :class:`~lbt.llm.output.Summary`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from lbt.chunk.chunker import DEFAULT_MAX_TOKENS, chunk_text
from lbt.errors import LLMError
from lbt.llm.client import LLMClient, Usage
from lbt.llm.output import Summary, parse_summary
from lbt.llm.prompts import translate_messages
from lbt.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class TranslationResult:
    """Translated text plus accounting."""

    text: str
    target_language: str
    usage: Usage


class Translator:
    """Translates free text and structured summaries."""

    def __init__(self, llm: LLMClient, *, max_tokens: int = 1024) -> None:
        self._llm = llm
        self._max_tokens = max_tokens

    async def translate(self, text: str, *, target_language: str) -> TranslationResult:
        """Translate ``text`` into ``target_language``."""
        if not text.strip():
            return TranslationResult("", target_language, Usage())

        completion = await self._llm.complete(
            translate_messages(text, target_language=target_language),
            max_tokens=self._max_tokens,
        )
        if completion.finish_reason == "length":
            raise LLMError("Translation exceeded the output token limit; use smaller chunks")
        logger.info(
            "translate.done",
            target_language=target_language,
            input_chars=len(text),
            output_chars=len(completion.text),
            total_tokens=completion.usage.total_tokens,
        )
        return TranslationResult(completion.text, target_language, completion.usage)

    async def translate_summary(
        self,
        summary: Summary,
        *,
        target_language: str,
        max_bullets: int | None = None,
    ) -> tuple[Summary, Usage]:
        """Translate a structured summary, keeping its shape."""
        if not summary.raw.strip():
            return summary, Usage()

        result = await self.translate(summary.raw, target_language=target_language)
        return parse_summary(result.text, max_bullets=max_bullets), result.usage

    async def translate_document(
        self,
        text: str,
        *,
        target_language: str,
        chunk_tokens: int = DEFAULT_MAX_TOKENS // 2,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> tuple[str, Usage]:
        """Translate a long document chunk by chunk (chunks run concurrently)."""
        if not text.strip():
            return "", Usage()

        chunks = chunk_text(text, max_tokens=chunk_tokens, overlap_tokens=0)
        if progress:
            progress("translate", 0, len(chunks))
        completed = 0

        async def translate_chunk(chunk_text: str) -> TranslationResult:
            nonlocal completed
            result = await self.translate(chunk_text, target_language=target_language)
            completed += 1
            if progress:
                progress("translate", completed, len(chunks))
            return result

        results = await asyncio.gather(*(translate_chunk(chunk.text) for chunk in chunks))
        total = Usage()
        for result in results:
            total = total + result.usage
        logger.info(
            "translate.document_done",
            target_language=target_language,
            chunks=len(chunks),
            total_tokens=total.total_tokens,
        )
        return "\n\n".join(result.text for result in results), total
