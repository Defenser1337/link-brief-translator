# Evaluation and benchmark

## Completed run (16 November 2026)

The repository includes a completed 50-article run: `evaluation/gazeta-50.json`
(150 rows, no failures) and the readable report
[`docs/evaluation-report.md`](evaluation-report.md).

| Strategy | ROUGE-L F1 | Cosine | Mean row time |
|---|---:|---:|---:|
| single-shot | 0.144 | 0.954 | 111.7 s |
| map-reduce | 0.130 | 0.952 | 286.5 s |
| refine | 0.134 | 0.952 | 192.2 s |

The run used Qwen2.5-1.5B-Instruct Q4_K_M via llama.cpp on CPU and
`multilingual-e5-small-q4` via an OpenAI-compatible `/v1/embeddings` endpoint.
The strategies were called directly, so the pipeline's `short/medium/long`
post-truncation was not applied; the report documents this limitation.

## Protocol

The evaluation uses 50 deterministic test-set items from `IlyaGusev/gazeta`,
seed 42, and a pinned dataset revision. The same article, truncated to the first
6000 estimated tokens when needed, is used for all three strategies. The result
JSON records IDs, references, generated summaries, failures, elapsed time,
ROUGE-L F1 (Unicode tokenizer) and cosine similarity of embedding vectors.
Embedding inputs use the first 400 Unicode characters to fit the 512-token window
of multilingual-e5-small; ROUGE-L is calculated on the complete output.
Failed items are reported explicitly; compare counts before comparing averages.
The generation is not guaranteed deterministic unless the model server is.

The chat model and embeddings must both be available through OpenAI-compatible
HTTP APIs. Configure `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` and
`EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY`. Use a multilingual
embedding model for Russian text. Never commit API keys.

```bash
uv sync --locked
export LLM_BASE_URL=http://localhost:8080/v1
export LLM_MODEL=qwen2.5
export EMBEDDING_BASE_URL=http://localhost:8081/v1
export EMBEDDING_MODEL=multilingual-e5-small
uv run python scripts/evaluate.py --output evaluation/gazeta.json
```

`--workers N` evaluates N articles concurrently while keeping the three
strategies of one article sequential; default 1. Use it when the chat server has
several slots, and keep total model concurrency within `MAX_CONCURRENCY`.
`--indices` selects an explicit comma-separated subset (used to split a resumed
run across servers). `--resume` continues a matching partial report. A completed
report is summarised in [`docs/evaluation-report.md`](evaluation-report.md) and
can be regenerated from the JSON with:

```bash
uv run python scripts/report_evaluation.py \
  --input evaluation/gazeta-50.json --output docs/evaluation-report.md
```

The default takes substantial time on CPU (at least 150 model runs). To check
configuration first, use `--count 1`; run the default 50 for the actual report.
The script writes partial results as it proceeds. If the pinned test parquet was
downloaded separately, supply `--data-file /path/to/0000.parquet`. To compare sequential and
parallel map-reduce on an identical local article:

```bash
uv run python scripts/benchmark.py path/to/article.txt --repeats 3 \
  --output evaluation/benchmark.json
```

The benchmark warms each configuration and records all wall times and their
mean speedup. Cache is bypassed by calling the strategy directly. Note CPU,
RAM, model quantization and server settings alongside the output; concurrency
may be slower on CPU. Actual result files must be produced on the test machine;
the scripts do not invent measurements.
