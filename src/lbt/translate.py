"""Translation orchestration.

Translation uses the same LLM endpoint as summarization. The summary is
translated as a whole JSON document (so title, tldr and bullets stay consistent)
and re-parsed into a :class:`~lbt.llm.output.Summary`.
"""

from __future__ import annotations

from dataclasses import dataclass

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
        logger.info(
            "translate.done",
            target_language=target_language,
            input_chars=len(text),
            output_chars=len(completion.text),
            total_tokens=completion.usage.total_tokens,
        )
        return TranslationResult(completion.text, target_language, completion.usage)

    async def translate_summary(
        self, summary: Summary, *, target_language: str
    ) -> tuple[Summary, Usage]:
        """Translate a structured summary, keeping its shape."""
        if not summary.raw.strip():
            return summary, Usage()

        result = await self.translate(summary.raw, target_language=target_language)
        return parse_summary(result.text), result.usage
