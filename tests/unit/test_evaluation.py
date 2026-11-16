"""Evaluation uses the same examples for all strategies and writes metrics."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from lbt.llm.client import Usage
from lbt.llm.output import parse_summary

spec = importlib.util.spec_from_file_location(
    "evaluate", Path(__file__).resolve().parents[2] / "scripts" / "evaluate.py"
)
assert spec is not None and spec.loader is not None
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


async def test_evaluation_keeps_same_examples_and_reports_metrics(tmp_path, monkeypatch):
    data = [
        {"text": "Первая статья.", "summary": "Первая статья."},
        {"text": "Вторая статья.", "summary": "Вторая статья."},
    ]
    monkeypatch.setenv("EMBEDDING_MODEL", "fake")
    monkeypatch.setattr(evaluate, "load_dataset", lambda *a, **kw: data)
    monkeypatch.setattr(
        evaluate.LLMClient, "from_settings", lambda settings: SimpleNamespace(aclose=_close)
    )
    calls = []

    class Strategy:
        async def summarize(self, text, options):
            calls.append(text)
            return SimpleNamespace(
                summary=parse_summary(
                    json.dumps(
                        {"title": "Статья", "tldr": "Первая статья. " * 100, "bullets": []},
                        ensure_ascii=False,
                    )
                ),
                chunks=1,
                usage=Usage(),
            )

    class Embeddings:
        async def create(self, **kwargs):
            assert all(len(text) <= 407 for text in kwargs["input"])
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[1.0, 0.0]), SimpleNamespace(embedding=[1.0, 0.0])]
            )

    class Client:
        def __init__(self, **kwargs):
            self.embeddings = Embeddings()

        async def close(self):
            pass

    monkeypatch.setattr(evaluate, "create_strategy", lambda *args: Strategy())
    monkeypatch.setattr(evaluate, "AsyncOpenAI", Client)
    output = tmp_path / "result.json"
    await evaluate.run(
        argparse.Namespace(
            split="test", revision="rev", seed=42, count=2, output=str(output), data_file=None
        )
    )
    report = json.loads(output.read_text())
    assert len(report["results"]) == 6
    assert calls[:3] == [calls[0]] * 3 and calls[3:] == [calls[3]] * 3
    assert report["aggregate"]["refine"]["success"] == 2
    assert report["aggregate"]["refine"]["cosine"] == 1.0
    assert report["results"][0]["rougeL"] > 0


async def _close():
    pass


report_spec = importlib.util.spec_from_file_location(
    "report_evaluation", Path(__file__).resolve().parents[2] / "scripts" / "report_evaluation.py"
)
assert report_spec is not None and report_spec.loader is not None
report_evaluation = importlib.util.module_from_spec(report_spec)
report_spec.loader.exec_module(report_evaluation)


def test_report_renders_aggregate_and_per_article_table() -> None:
    rows = []
    for index in (10, 20):
        for strategy, rouge in (("single-shot", 0.2), ("map-reduce", 0.3), ("refine", 0.4)):
            rows.append(
                {
                    "index": index,
                    "strategy": strategy,
                    "reference": "ref",
                    "truncated": False,
                    "summary": "summary",
                    "rougeL": rouge,
                    "cosine": 0.9,
                    "chunks": 1,
                    "tokens": 10,
                    "seconds": 1.0,
                }
            )
    document = report_evaluation.render(
        {
            "metadata": {
                "indices": [10, 20],
                "revision": "rev",
                "seed": 42,
                "chat_model": "chat",
                "embedding_model": "embed",
                "python": "3.12",
                "length": "medium",
                "max_bullets": 7,
                "selection": "same text",
            },
            "results": rows,
        },
        "evaluation/test.json",
    )
    assert "Статус: **завершена**" in document
    assert "| single-shot | 2 | 0 | 0.200 | 0.900 |" in document
    assert "| 10 | 0.200 | 0.900 | 0.300 | 0.900 | 0.400 | 0.900 |" in document
    assert "evaluation/test.json" in document
