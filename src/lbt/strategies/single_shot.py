"""One prompt for the whole article."""

from __future__ import annotations

from lbt.chunk.chunker import estimate_tokens
from lbt.errors import StrategyError
from lbt.llm.client import LLMClient
from lbt.llm.output import parse_summary
from lbt.llm.prompts import summarize_messages
from lbt.strategies.base import StrategyResult, SummarizeOptions

#: Hard cap on the input prompt (tokens); long articles should use map-reduce.
DEFAULT_MAX_INPUT_TOKENS = 6000


class SingleShotStrategy:
    """Send the article as one prompt. Fastest, best for short texts."""

    name = "single-shot"

    def __init__(self, llm: LLMClient, *, max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS) -> None:
        self._llm = llm
        self._max_input_tokens = max_input_tokens

    async def summarize(self, text: str, options: SummarizeOptions | None = None) -> StrategyResult:
        options = options or SummarizeOptions()
        if not text.strip():
            raise StrategyError("Cannot summarize an empty document")

        tokens = estimate_tokens(text)
        if tokens > self._max_input_tokens:
            raise StrategyError(
                f"Document is too long for single-shot summarization "
                f"(~{tokens} tokens > {self._max_input_tokens}); use map-reduce or refine"
            )

        if options.progress:
            options.progress("summarize", 0, 1)
        completion = await self._llm.complete(
            summarize_messages(
                text,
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
