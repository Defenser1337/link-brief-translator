"""Evaluate three strategies on the same deterministic Gazeta subset.

Example: uv run python scripts/evaluate.py --output evaluation/results.json
Requires a chat endpoint and an OpenAI-compatible embeddings endpoint.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import random
import re
import time
from pathlib import Path

from datasets import load_dataset
from openai import AsyncOpenAI
from rouge_score import rouge_scorer

from lbt.chunk.chunker import chunk_text
from lbt.config import Settings
from lbt.llm.client import LLMClient
from lbt.strategies import create_strategy
from lbt.strategies.base import SummarizeOptions


class UnicodeTokenizer:
    def tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a) * sum(x * x for x in b))
    return dot / norm if norm else 0.0


async def evaluate_row(
    *,
    index: int,
    strategy: str,
    source: str,
    reference: str,
    truncated: bool,
    llm: LLMClient,
    embeddings: AsyncOpenAI,
    embedding_model: str,
    scorer: rouge_scorer.RougeScorer,
) -> dict:
    """Evaluate one strategy on one article."""
    row = {
        "index": index,
        "strategy": strategy,
        "reference": reference,
        "truncated": truncated,
    }
    started = time.perf_counter()
    try:
        result = await create_strategy(strategy, llm).summarize(
            source, SummarizeOptions(language="ru")
        )
        summary = result.summary.as_text()
        prefix = "query: " if "e5" in embedding_model.lower() else ""
        vectors = await embeddings.embeddings.create(
            model=embedding_model,
            input=[prefix + reference[:400], prefix + summary[:400]],
        )
        row.update(
            summary=summary,
            rougeL=scorer.score(reference, summary)["rougeL"].fmeasure,
            cosine=cosine(vectors.data[0].embedding, vectors.data[1].embedding),
            chunks=result.chunks,
            tokens=result.usage.total_tokens,
        )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["seconds"] = round(time.perf_counter() - started, 3)
    return row


async def run(args: argparse.Namespace) -> None:
    settings = Settings()
    embedding_url = os.environ.get("EMBEDDING_BASE_URL", settings.llm_base_url)
    embedding_model = os.environ.get("EMBEDDING_MODEL")
    if not embedding_model:
        raise SystemExit(
            "Set EMBEDDING_MODEL and EMBEDDING_BASE_URL for an OpenAI-compatible embedding server."
        )
    if args.data_file:
        data = load_dataset("parquet", data_files=str(args.data_file), split="train")
    else:
        data = load_dataset("IlyaGusev/gazeta", split=args.split, revision=args.revision)
    if getattr(args, "indices", None):
        indices = [int(item) for item in args.indices.split(",") if item.strip()]
    else:
        indices = random.Random(args.seed).sample(range(len(data)), args.count)  # noqa: S311
    scorer = rouge_scorer.RougeScorer(["rougeL"], tokenizer=UnicodeTokenizer())
    llm = LLMClient.from_settings(settings)
    embeddings = AsyncOpenAI(
        base_url=embedding_url, api_key=os.environ.get("EMBEDDING_API_KEY", settings.llm_api_key)
    )
    report = {
        "metadata": {
            "dataset": "IlyaGusev/gazeta",
            "revision": args.revision,
            "split": args.split,
            "seed": args.seed,
            "indices": indices,
            "chat_model": settings.llm_model,
            "embedding_model": embedding_model,
            "python": platform.python_version(),
            "selection": "same text for all strategies; first 6000 estimated tokens",
            "length": "medium",
            "max_bullets": 7,
            "embedding_input": "first 400 Unicode characters of reference and summary",
        },
        "results": [],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if getattr(args, "resume", False) and output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        for key in ("revision", "split", "seed", "indices", "chat_model", "embedding_model"):
            if previous["metadata"][key] != report["metadata"][key]:
                raise SystemExit(f"Cannot resume: {key} differs from existing report")
        report = previous
    completed = {(row["index"], row["strategy"]) for row in report["results"]}
    workers = max(1, int(getattr(args, "workers", 1)))
    semaphore = asyncio.Semaphore(workers)
    output_lock = asyncio.Lock()

    async def evaluate_article(index: int) -> None:
        article = data[index]
        chunks = chunk_text(article["text"], max_tokens=6000, overlap_tokens=0)
        source = chunks[0].text if chunks else ""
        reference = article["summary"]
        for strategy in ("single-shot", "map-reduce", "refine"):
            if (index, strategy) in completed:
                continue
            async with semaphore:
                row = await evaluate_row(
                    index=index,
                    strategy=strategy,
                    source=source,
                    reference=reference,
                    truncated=len(chunks) > 1,
                    llm=llm,
                    embeddings=embeddings,
                    embedding_model=embedding_model,
                    scorer=scorer,
                )
                async with output_lock:
                    report["results"].append(row)
                    output.write_text(
                        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                    )

    try:
        await asyncio.gather(*(evaluate_article(index) for index in indices))
        report["results"].sort(key=lambda row: (row["index"], row["strategy"]))
        report["aggregate"] = {}
        for strategy in ("single-shot", "map-reduce", "refine"):
            rows = [r for r in report["results"] if r["strategy"] == strategy]
            valid = [r for r in rows if "rougeL" in r]
            report["aggregate"][strategy] = {
                "success": len(valid),
                "failed": len(rows) - len(valid),
                "rougeL": sum(r["rougeL"] for r in valid) / len(valid) if valid else None,
                "cosine": sum(r["cosine"] for r in valid) / len(valid) if valid else None,
                "seconds": sum(r["seconds"] for r in rows),
                "mean_seconds": sum(r["seconds"] for r in rows) / len(rows) if rows else 0.0,
            }
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        await llm.aclose()
        await embeddings.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--data-file", type=Path, help="Local parquet file from the pinned dataset split"
    )
    parser.add_argument("--revision", default="c4d8e46f79e17c4a864a320e6773436dc28fddd8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument(
        "--indices",
        help="Comma-separated dataset indices; overrides the deterministic --count sample.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of articles evaluated concurrently (each article's strategies stay sequential)."
        ),
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume a matching partial result file"
    )
    parser.add_argument("--output", default="evaluation/gazeta.json")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
