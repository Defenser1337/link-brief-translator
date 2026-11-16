"""Compare map-reduce with one and four concurrent model requests."""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import statistics
import time
from pathlib import Path

from lbt.config import Settings
from lbt.llm.client import LLMClient
from lbt.strategies.map_reduce import MapReduceStrategy


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("article", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("evaluation/benchmark.json"))
    args = parser.parse_args()
    text = args.article.read_text(encoding="utf-8")
    settings = Settings()
    measurements = {}
    for concurrency in (1, 4):
        llm = LLMClient.from_settings(settings.model_copy(update={"max_concurrency": concurrency}))
        try:
            strategy = MapReduceStrategy(llm)
            await strategy.summarize(text)  # warm-up
            times = []
            for _ in range(args.repeats):
                started = time.perf_counter()
                await strategy.summarize(text)
                times.append(time.perf_counter() - started)
            measurements[str(concurrency)] = times
        finally:
            await llm.aclose()
    result = {
        "model": settings.llm_model,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "input": str(args.article),
        "repeats": args.repeats,
        "seconds": measurements,
        "speedup": statistics.mean(measurements["1"]) / statistics.mean(measurements["4"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
