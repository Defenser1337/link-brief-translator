# Architecture

`link-brief-translator` turns a URL into a structured summary and a translation. This
document describes the module layout, the data flow and the decisions behind it.

## Data flow

```
 POST /summarize {url, language, strategy, ...}
        │
        ▼
 ┌──────────────┐   robots.txt (per origin, cached, Crawl-delay)
 │ fetch layer  │──────────────────────────────────────────────┐
 │ HttpFetcher  │──thin page──▶ PlaywrightFetcher (optional)    │
 └──────┬───────┘                                              │
        │ HTML                                                 │
        ▼                                                      │
 ┌──────────────┐  readability-lxml → paragraphs + metadata    │
 │ extract.py   │                                              │
 └──────┬───────┘                                              │
        ▼                                                      │
 ┌──────────────┐  NFKC, boilerplate lines, citations,         │
 │ cleaner.py   │  hyphenation, duplicates, whitespace         │
 └──────┬───────┘                                              │
        ▼                                                      ▼
 ┌──────────────┐     cache: article by URL ────────────────────
 │  chunker.py  │  sentences → ~800-token chunks with overlap
 └──────┬───────┘
        ▼
 ┌────────────────────────────────────────────────────────────┐
 │ strategies/  single-shot | map-reduce | refine             │
 │              (LLMClient → /v1/chat/completions)            │
 └──────┬─────────────────────────────────────────────────────┘
        │ structured Summary (title / tldr / bullets)
        ▼
 ┌──────────────┐  summary + optional translation (same LLM)
 │ translate.py │
 └──────┬───────┘
        ▼
 SummarizeResult  ──▶ API JSON / CLI text
```

Three cache layers sit beside the flow: article (normalized URL), summary (SHA-256 of the
cleaned text + language + strategy + options) and translation (SHA-256 of the summary + target
language). Article keys carry a cache version so prompt/parser/extraction changes invalidate
them; summary and translation keys also carry the `CACHE_PROFILE` namespace, so moving to
another model does not serve stale results. Only content-addressed summary/translation entries
can be reused across URLs.

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | `pydantic-settings` model; every value comes from the environment. |
| `logging.py` | structlog JSON/console output, correlation ids via context vars. |
| `urls.py` | URL validation/normalization (http/https only, fragments dropped). |
| `errors.py` | Domain errors (`FetchError`, `RobotsDisallowedError`, `ExtractionError`, `LLMError`, `StrategyError`) mapped to HTTP codes by the API. |
| `fetch/` | robots.txt parsing/caching, async HTTP fetcher, readability extraction, optional Playwright fallback, thin-page detection. |
| `clean/` | Deterministic regex pipeline with statistics. |
| `chunk/` | Sentence-aware chunking with an estimated token budget and overlap. |
| `llm/` | OpenAI-compatible client (retries, semaphore, usage), prompts, summary parser with plain-text fallback. |
| `strategies/` | `single-shot`, `map-reduce`, `refine`, factory and `auto` selection. |
| `translate.py` | Translation of free text, whole documents and structured summaries. |
| `cache.py` | Async SQLite key/value store with TTLs and stats. |
| `pipeline.py` | Orchestration of all of the above, cache-aware. |
| `api/` | FastAPI factory, routes, schemas, error mapping, request ids. |
| `cli.py` | typer commands: `summarize`, `article`, `translate`, `cache`, `serve`, `version`. |
| `ui/` | Streamlit demo that only calls the HTTP API. |

## Decisions (ADRs)

### ADR-1: FastAPI core, Streamlit as a thin client
All business logic lives behind the API. The UI cannot drift from the API contract and can be
replaced without touching the pipeline. It also gives compose two real services.

### ADR-2: Fetcher protocol with an HTTP-first chain
`Fetcher` is a tiny protocol (`async fetch(url) -> FetchResult`), so tests inject fakes and the
browser fallback is just another implementation. Plain `httpx` is the fast path; Chromium is
used only when the visible text is suspiciously short and `PLAYWRIGHT_ENABLED=true`. robots.txt
is checked by both transports through one shared cache, so rendering JS never bypasses
politeness rules.

### ADR-3: Strategy pattern for summarization
All strategies implement `summarize(text, options) -> StrategyResult`. `auto` picks
`single-shot` when the document fits in one chunk and `map-reduce` otherwise. A new strategy
only has to implement the protocol and be registered in the factory.

### ADR-4: Estimated tokens instead of a tokenizer
A tokenizer would tie the app to one model family and slow down chunking. `estimate_tokens`
uses `max(words, len(text) // 4)`, which over-estimates for English/Russian and keeps chunks
safely below small context windows. The same estimate is used by chunking, strategy selection
and reduce batching.

### ADR-5: Content-addressed caching
Article entries are keyed by normalized URL (TTL `CACHE_TTL_HOURS`); summary and translation
entries by content hashes plus the options that influenced them. A changed article can never
return a stale summary, and identical text served from mirrors still hits the cache. All keys
contain a cache version constant, and summary/translation keys also carry a `CACHE_PROFILE`
namespace, so a prompt/parser/extraction change or a model switch invalidates old entries
instead of serving them. SQLite was chosen over Redis: no extra service, survives restarts, fits
the ≤24 GB budget.

### ADR-6: One LLM client, no hardcoded models
`LLMClient` is the only place that talks to the model. It reads `LLM_BASE_URL`, `LLM_MODEL` and
`LLM_API_KEY` from the environment, bounds concurrency with a semaphore, retries transient
failures (timeouts, connection errors, 429, 5xx) with exponential backoff, and records token
usage. Any OpenAI-compatible server works: Ollama, llama.cpp, vLLM, OpenRouter, Groq.

### ADR-7: Lenient JSON parsing, strict malformed-JSON handling
Final summaries are requested as `{"title", "tldr", "bullets"}`, but small local models
sometimes wrap JSON in fences, rename keys or ignore the format. `parse_summary` strips fences,
searches for the outermost JSON object and accepts common key aliases. Non-JSON answers still get
a plain-text fallback, but JSON-looking output that is malformed or has no summary fields raises
`LLMError`; raw JSON must never leak into the user-visible title or summary.

## Error handling

| Error | HTTP | Meaning |
|---|---|---|
| `InvalidUrlError` | 400 | Not an absolute http(s) URL. |
| `RobotsDisallowedError` | 403 | robots.txt forbids this URL. |
| `ExtractionError` | 422 | Page has no usable article text. |
| `StrategyError` | 422 | Input unfit for the requested strategy (e.g. too long for `single-shot`). |
| `ValueError` | 400 | Unknown strategy / invalid option combination. |
| `FetchError` | 502 | Network failure, bad status, binary or oversized body. |
| `LLMError` | 503 | Model endpoint failed or returned empty/malformed output. |

Each response carries `X-Request-ID`, which is also bound into every log event for the request.

## Testing strategy

* **Unit** — robots.txt matrix, URL handling, cleaner rules, chunker budgets, cache TTLs,
  prompts, summary parser, strategies with a scripted LLM, LLM client with `httpx2.MockTransport`,
  CLI via `CliRunner`.
* **Integration** — API routes with `TestClient` and an injected fake pipeline; pipeline with a
  fake fetcher, scripted LLM and real SQLite cache.
* **Slow/e2e** — `pytest -m slow` (requires `LBT_E2E=1`) runs a real fetch against a real,
  locally served model; excluded from CI.

CI runs Ruff (lint + format), mypy (strict, `src/lbt`), pytest with coverage on Python 3.11 and
3.12, and fails below 70 % coverage. The UI is excluded from coverage but its helpers are
tested.

## Background jobs, progress and digests

`POST /jobs` validates a batch of at most 50 URLs and persists a job in
`CACHE_DIR/jobs.sqlite3`. The application starts an asyncio task, limits concurrent
articles with a semaphore, and persists each article's stage, chunk counters,
result or error. Strategy callbacks report completed map/refine chunks; translation
reports its own chunks. Reduce is a separate stage, so a completed chunk bar does
not mean the whole job has finished. `GET /jobs` and `GET /jobs/{id}` expose the
history and `GET /jobs/{id}/export` returns Markdown or JSON. Partial failures are
kept per URL. On process restart unfinished jobs are marked failed; restart or
retry them explicitly. This in-process worker and scheduler assume a single API
process, and job history does not expire with the article cache.

The UI sends a batch job and polls the history in a Streamlit fragment. RSS feeds
are stored in the same database. APScheduler runs daily at `RSS_HOUR` in
`RSS_TIMEZONE`; new links become a digest job, successful links are deduplicated,
and failed links are retried by a subsequent digest. YouTube URLs go through a
transcript adapter; normal HTTP extraction remains the fallback for other hosts.

The requested `short`, `medium` and `long` summaries are capped at 80, 160 and
300 words, respectively, including the title. Whole bullet points that no longer
fit are omitted. Chunk token counts are estimates rather than exact model tokens.
