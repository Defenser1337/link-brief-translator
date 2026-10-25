# link-brief-translator

Summarize and translate articles via URL.

Paste a link, get a cleaned, structured summary of the article and its translation into the
target language. Built as a small but complete software product around ready-made LLM models
(accessed via an OpenAI-compatible HTTP API), with a focus on infrastructure and engineering
quality.

## Features

- **Asynchronous scraping** with `robots.txt` compliance, including JS-rendered pages
  (Playwright fallback).
- **Text cleaning** with regex pipelines and boilerplate extraction.
- **Summarization strategies:** `single-shot` / `map-reduce` / `refine`, selectable per request.
- **Translation** into a target language via the same LLM endpoint.
- **URL-based cache** — repeated requests are served instantly.
- **FastAPI** (REST API) + **Streamlit** (web UI) + **CLI**.

## Status

Feature-complete; see [docs/architecture.md](docs/architecture.md) for the design and decisions
and [PROJECT.md](PROJECT.md) (local) for the working plan.

| Layer | State |
|---|---|
| Bootstrap, CI, pre-commit | done |
| Config (env only), structured logging | done |
| Fetch: robots.txt, HTTP, extraction, JS fallback | done |
| Cleaning (regex) and token-aware chunking | done |
| LLM client, summarization strategies, translation | done |
| SQLite URL cache and end-to-end pipeline | done |
| FastAPI service and CLI | done |
| Streamlit UI and Docker packaging | done |
| Docs, diagrams and tests | done |

## Architecture

```
URL ──▶ robots.txt ──▶ HTTP fetch ──(thin page)──▶ Playwright render
                          │
                          ▼
                extract (readability) ──▶ clean (regex) ──▶ chunk
                          │                                  │
                          ▼                                  ▼
                 article cache (URL)            single-shot / map-reduce / refine
                                                             │
                                                             ▼
                                      summary cache (text hash) ──▶ translate
                                                                       │
                                                                       ▼
                                              FastAPI · CLI · Streamlit UI
```

Longer version, including ADRs, cache keys and the error→HTTP mapping:
[docs/architecture.md](docs/architecture.md).

## How fetching works

`build_fetcher()` wires the pipeline's fetch stage:

1. **robots.txt** is parsed once per origin and cached (`Crawl-delay` honoured). `Allow` /
   `Disallow` support `*` and `$`, longest rule wins, `Allow` wins ties. The HTTP *and* the
   browser transport share the same cache, so rendering JavaScript never bypasses politeness.
2. **HTTP fetch** (`httpx`, streaming) with retries and exponential backoff for timeouts,
   connection errors, 429 and 5xx. Non-text responses and bodies above `FETCH_MAX_BYTES` are
   rejected.
3. **Extraction**: `readability-lxml` isolates the article, then the DOM is converted to plain
   text with paragraph boundaries, dropping nav/scripts/footer boilerplate.
4. **JS fallback**: if the page's visible text is thinner than ~400 characters and
   `PLAYWRIGHT_ENABLED=true`, the URL is re-rendered in headless Chromium. If rendering fails,
   the plain-HTTP result is kept.

## Summarization strategies

| Strategy | How it works | When to use |
|---|---|---|
| `single-shot` | One prompt with the whole article (rejects inputs above ~6000 tokens). | Short articles; fastest and cheapest. |
| `map-reduce` | Chunk → summarize chunks concurrently → merge notes (extra merge levels if needed) → final JSON summary. | Long articles; default for big inputs. |
| `refine` | Feed chunks sequentially, updating a rolling summary after each one. | Best quality, slowest (calls are sequential). |
| `auto` | Picks `single-shot` for small documents, `map-reduce` otherwise. | Default. |

The final answer is requested as a small JSON object (`title`, `tldr`, `bullets`) and parsed
leniently — fenced or malformed JSON falls back to plain text, so a formatting slip never fails
the request. Translation reuses the same endpoint and translates the summary as one document;
it never re-summarizes.

### Caching

The SQLite cache (`CACHE_DIR/cache.sqlite3`, TTL `CACHE_TTL_HOURS`) stores three independent
layers:

| Layer | Key | Effect |
|---|---|---|
| Article | normalized URL | Repeated requests skip fetching and extraction. |
| Summary | SHA-256 of cleaned text + language + strategy + options | Different source text (e.g. a mirror with new content) automatically misses; identical text from another URL still hits. |
| Translation | SHA-256 of the summary + target language | Translating the same summary again is free. |

Cache entries are content-addressed on purpose: the cache can never serve a summary that does
not match the article text it was produced from. `use_cache=false` bypasses reads.

### LLM client

All model calls go through one wrapper (`lbt/llm/client.py`): environment-configured endpoint
and model, bounded concurrency (`MAX_CONCURRENCY`), retries with exponential backoff on
timeouts / connection errors / 429 / 5xx, and per-call token accounting with structured logs.

## Running

```bash
lbt serve                                   # FastAPI on http://127.0.0.1:8000 (docs at /docs)
lbt summarize https://en.wikipedia.org/wiki/Information_retrieval --lang ru --strategy map-reduce
lbt summarize <url> --to de --full-text     # summary + full text in German
lbt article <url>                           # cleaned text only (debugging extraction)
lbt translate "Hello world" --to ru
lbt cache stats
```

### REST API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/summarize` | Fetch + summarize + optional translation. |
| `GET` | `/article?url=...` | Cleaned article text only. |
| `POST` | `/translate` | Translate arbitrary text. |
| `GET` | `/health` | Version, model, strategies, cache state. |
| `GET` | `/cache/stats` | Entries, hits, misses, hit rate. |
| `GET` | `/cache/{key}` | One cache entry. |
| `DELETE` | `/cache` | Clear the cache. |

```bash
curl -s http://localhost:8000/summarize -X POST \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://en.wikipedia.org/wiki/Information_retrieval",
       "language":"ru","strategy":"map-reduce","target_language":"en"}'
```

Domain errors map to HTTP codes: invalid URL `400`, robots.txt `403`, extraction/strategy
problems `422`, upstream fetch `502`, model failure `503`. Every response carries an
`X-Request-ID` header that matches the `correlation_id` in the JSON logs.

### Web UI

The Streamlit app is a thin client over the API:

```bash
lbt serve &                                        # or: uvicorn lbt.api.app:app
uv run streamlit run src/lbt/ui/app.py             # http://localhost:8501
```

`LBT_API_URL` (default `http://127.0.0.1:8000`) and `LBT_API_TIMEOUT` configure it.

### Docker

```bash
# api + ui, model served by the bundled llama.cpp profile
mkdir -p models && cp /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf models/model.gguf
docker compose --profile local-model up --build   # api :8000, ui :8501

# or use a model that is already running on the host (Ollama, llama-server, ...)
LLM_BASE_URL=http://host.docker.internal:11434/v1 LLM_MODEL=qwen2.5:1.5b \
  docker compose up -d --build api ui
```

The image is multi-stage (`uv` sync in a builder stage), runs as a non-root user, ships a
`HEALTHCHECK`, and keeps the SQLite cache on the `cache` volume at `/data/cache`. The UI runs
from the same image with a different command. `.github/workflows/docker.yml` builds and pushes
to Docker Hub on `main` and version tags when the `PUSH_TO_DOCKERHUB` repository variable is
`true` (secrets: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`).

### Demo

A five-minute demo flow (Docker stack, UI, CLI, cache hit, error path) and a rehearsal checklist
live in [docs/demo.md](docs/demo.md).

## Configuration

All settings come from environment variables (a `.env` file is read if present); see
[`.env.example`](.env.example) for the full list. The model is **never** hardcoded — point
`LLM_BASE_URL` / `LLM_MODEL` at Ollama, llama.cpp (`llama-server`), vLLM or a cloud API.

| Var | Purpose | Default |
|---|---|---|
| `LLM_BASE_URL` | OpenAI-compatible endpoint | `http://localhost:11434/v1` |
| `LLM_MODEL` | model id | `qwen2.5:1.5b` |
| `LLM_API_KEY` | api key (dummy for local) | `not-needed` |
| `CACHE_DIR` / `CACHE_TTL_HOURS` | URL cache location / lifetime | `.cache` / `24` |
| `FETCH_USER_AGENT` | polite UA string | `lbt/0.1 (+repo-url)` |
| `RESPECT_ROBOTS` | enforce robots.txt | `true` |
| `PLAYWRIGHT_ENABLED` | JS-page fallback toggle | `false` |
| `MAX_CONCURRENCY` | LLM calls semaphore | `4` |
| `LOG_LEVEL` / `LOG_FORMAT` | logging | `INFO` / `json` |

## Development

```bash
uv sync                              # install deps
uv run pre-commit install            # hooks
uv run pytest -m "not slow"          # unit + integration tests (mocked, fast)
uv run pytest --cov                  # coverage (gate: 70 %)
LBT_E2E=1 uv run pytest -m slow      # real page + real local model (opt-in)
```

| Suite | Covers |
|---|---|
| `tests/unit` | robots.txt matrix, URLs, cleaner, chunker, cache TTLs, prompts, parser, strategies (scripted LLM), LLM client (`httpx2.MockTransport`), CLI, UI helpers |
| `tests/integration` | API routes with `TestClient` + injected pipeline; pipeline with fake fetcher/LLM and real SQLite |
| `tests/e2e` | opt-in fetch + summarize against a real model (`LBT_E2E=1`) |

JS-rendered pages need a browser binary: `uv run playwright install chromium`
(off by default).

### Project layout

```
src/lbt/
├── config.py        # pydantic-settings, env only
├── logging.py       # structlog JSON logs + correlation ids
├── errors.py        # domain errors mapped to HTTP/CLI codes
├── urls.py          # URL validation/normalization
├── clean/cleaner.py # regex pipeline: boilerplate, citations, unicode, whitespace
├── chunk/chunker.py # sentence-aware chunking with token estimate + overlap
├── translate.py     # translation of text / structured summaries
├── cache.py         # SQLite cache: article / summary / translation layers
├── pipeline.py      # fetch -> clean -> chunk -> summarize -> translate
├── llm/
│   ├── client.py    # OpenAI-compatible wrapper: retries, semaphore, usage
│   ├── prompts.py   # summarization / reduce / refine / translation prompts
│   └── output.py    # forgiving JSON summary parser
├── strategies/      # single-shot, map-reduce, refine + factory/auto selection
├── api/             # FastAPI app, routes, pydantic schemas
├── cli.py           # typer CLI: summarize / article / translate / cache / serve
├── ui/app.py        # Streamlit client for the API
└── fetch/
    ├── robots.py    # robots.txt parser + per-origin cache
    ├── http_fetcher.py  # async httpx fetcher (retries, limits)
    ├── browser_fetcher.py  # Playwright fallback
    ├── extract.py   # readability + HTML -> text
    └── fallback.py  # thin-page detection and fetch chain
```

## Known limitations

- **Extraction is heuristic.** Readability handles typical news/blog/Wikipedia pages well;
  heavy single-page apps still need `PLAYWRIGHT_ENABLED=true`, and paywalled pages will yield
  only the visible teaser.
- **Summary quality follows the model.** A 1.5B model is fast and runs on 8 GB RAM but
  occasionally merges bullets or misses details; point `LLM_MODEL` at a larger model for better
  output — the application code does not change.
- **Prompt changes invalidate the cache via a version constant**, but summaries produced by an
  older *model* are reused until `CACHE_TTL_HOURS` expires or `lbt cache clear` runs.
- **robots.txt is implemented in-house** (wildcards, anchors, longest match, `Crawl-delay`);
  sitemaps and `Request-rate` are not supported.
- **One process, one SQLite file.** Fine for a demo/deployment on a single host; multiple
  replicas would need a shared cache or sticky routing.

## License

See [LICENSE](LICENSE).
