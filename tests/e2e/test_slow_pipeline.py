"""End-to-end smoke test against a real page and a real local model.

Deselected in CI. Run locally with a model server (llama.cpp / Ollama):

    LBT_E2E=1 uv run pytest -m slow
"""

from __future__ import annotations

import os

import pytest

from lbt.pipeline import Pipeline, SummarizeRequest

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("LBT_E2E") != "1",
        reason="set LBT_E2E=1 (and configure LLM_BASE_URL/LLM_MODEL) to run",
    ),
]

URL = "https://en.wikipedia.org/wiki/Information_retrieval"


async def test_real_fetch_and_summary() -> None:
    async with Pipeline.from_settings() as pipeline:
        result = await pipeline.summarize(SummarizeRequest(url=URL, language="en", use_cache=False))

    assert result.summary.tldr
    assert result.summary.bullets
    assert result.usage.total_tokens > 0
    assert result.elapsed_ms > 0
