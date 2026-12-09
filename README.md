# link-brief-translator

Summarize and translate articles via URL.

Paste a link, get a cleaned, structured summary of the article and its translation into the
target language. Built as a small but complete software product around ready-made LLM models
(accessed via an OpenAI-compatible HTTP API), with a focus on infrastructure and engineering
quality.

## Quick start (Docker)

```bash
docker compose --profile local-model up --build
```

Open the UI at <http://localhost:8501> (API at <http://localhost:8000>, docs at `/docs`). The
first start downloads a ~1.1 GB Qwen2.5-1.5B GGUF into the `llama-cache` volume; wait for the
`llama-server` log to report that the model is loaded before the first request. The download is
not repeated on later starts. To use a model that is already running on the host instead:

```bash
LLM_BASE_URL=http://host.docker.internal:11434/v1 LLM_MODEL=qwen2.5:1.5b \
  docker compose up -d --build api ui
```

## Requirements

- **Docker + Compose v2** for the one-command demo, or **Python 3.11+ and uv** for local runs.
- **CPU only**; no GPU is required. The bundled 1.5B Q4 model needs roughly 2 GB of RAM, plus
  the API/UI processes; 8 GB is comfortable and a 3B model needs about 3–4 GB more than 1.5B.
- **Disk:** ~1.1 GB for the default 1.5B GGUF (~2 GB for 3B); the model is cached in a Docker
  volume.
- **Network:** outbound HTTPS to the target pages, their `robots.txt`, Hugging Face on the
  first Docker start, and the OpenAI-compatible model endpoint (local or remote).
- **External services:** only an OpenAI-compatible LLM endpoint. Ollama, llama.cpp, vLLM,
  OpenRouter/Groq and other compatible APIs can be selected with environment variables; no
  application code changes are needed.

## Features

- **Asynchronous scraping** with `robots.txt` compliance, including JS-rendered pages
  (Playwright fallback).
- **Text cleaning** with regex pipelines and boilerplate extraction.
- **Summarization strategies:** `single-shot` / `map-reduce` / `refine`, selectable per request.
- **Translation** into a target language via the same LLM endpoint.
- **URL-based cache** — repeated requests are served instantly.
- **FastAPI** (REST API) + **Streamlit** (web UI) + **CLI**.
- **Background jobs** for lists of URLs with progress, persistent history and Markdown/JSON exports.
- **YouTube transcripts** and daily RSS digests (configure `RSS_HOUR` / `RSS_TIMEZONE`).

## Status

The application supports batch jobs, progress, exports, RSS digests, and YouTube transcripts.
The 50-article Gazeta evaluation is complete; see
[docs/evaluation-report.md](docs/evaluation-report.md) for the results and
[docs/evaluation.md](docs/evaluation.md) for the procedure. Architecture decisions are in
[docs/architecture.md](docs/architecture.md).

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
| Background jobs, batch URLs, length, UI progress/history | implemented |
| Strategy evaluation on 50 Gazeta articles and concurrency benchmark | done; see [docs/evaluation-report.md](docs/evaluation-report.md) |
| YouTube transcripts and optional RSS digest | implemented |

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
leniently for fences and common key aliases. Plain-text answers still fall back gracefully, but
JSON-looking output that is malformed or lacks summary fields is rejected as an `LLMError`, so a
broken model answer is never shown as the article title or summary. Translation reuses the same
endpoint and translates the summary as one document; it never re-summarizes.

### Caching

The SQLite cache (`CACHE_DIR/cache.sqlite3`, TTL `CACHE_TTL_HOURS`) stores three independent
layers:

| Layer | Key | Effect |
|---|---|---|
| Article | cache version + normalized URL | Repeated requests skip fetching and extraction. |
| Summary | cache version + `CACHE_PROFILE` + SHA-256 of cleaned text + language + strategy + options | Different source text (e.g. a mirror with new content) automatically misses; identical text from another URL still hits. |
| Translation | cache version + `CACHE_PROFILE` + SHA-256 of the summary + target language | Translating the same summary again is free. |

The cache version is bumped when prompts, output parsing, extraction or cleaning change.
`CACHE_PROFILE` defaults to `LLM_MODEL@LLM_BASE_URL` (set by `Pipeline.from_settings`); the
Compose file derives it from `LLM_MODEL`/`LLAMA_HF_REPO` so switching the bundled GGUF or model
id misses old entries automatically. Set it explicitly for other deployments — serving a URL
from llama.cpp under a different GGUF is otherwise invisible to the client.
`use_cache=false` bypasses both reads and writes.

### LLM client

All model calls go through one wrapper (`lbt/llm/client.py`): environment-configured endpoint
and model, bounded concurrency (`MAX_CONCURRENCY`), retries with exponential backoff on
timeouts / connection errors / 429 / 5xx, and per-call token accounting with structured logs.

## Running

```bash
lbt serve                                   # FastAPI on http://127.0.0.1:8000 (docs at /docs)
lbt summarize https://en.wikipedia.org/wiki/Information_retrieval --lang ru --length short --strategy map-reduce
lbt summarize <url> --to de --full-text     # summary + full text in German
lbt article <url>                           # cleaned text only (debugging extraction)
lbt translate "Hello world" --to ru
lbt cache stats
```

### REST API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/summarize` | Fetch + summarize + optional translation. |
| `POST` / `GET` | `/jobs` | Create a background job with a list of URLs / list history. |
| `GET` | `/jobs/{id}` | Job status, per-URL results and chunk progress. |
| `GET` | `/jobs/{id}/export?format=md\|json` | Download completed or failed jobs. |
| `GET` / `POST` / `DELETE` | `/rss` | List, add and remove subscriptions. |
| `POST` | `/rss/digest` | Create a digest job from new feed entries. |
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
# Use models/model.gguf if present; otherwise it downloads a GGUF on first start
# (~1.1 GB, kept in the llama-cache volume; override with LLAMA_HF_REPO).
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

A ten-minute demo flow (Docker stack, UI, CLI, batch job, cache hit, error path) and a rehearsal
checklist live in [docs/demo.md](docs/demo.md).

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
| `CACHE_PROFILE` | cache namespace; change when switching models | `LLM_MODEL@LLM_BASE_URL` |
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
│   └── output.py    # JSON summary parser with plain-text fallback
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

## Evaluation and benchmarking

The completed 50-article Gazeta run is in
[docs/evaluation-report.md](docs/evaluation-report.md) (single-shot ROUGE-L 0.144,
map-reduce 0.130, refine 0.134). [docs/evaluation.md](docs/evaluation.md) documents the
protocol, embedding endpoint configuration and sequential/parallel benchmark.

## Known limitations

- **Extraction is heuristic.** Readability handles typical news/blog/Wikipedia pages well;
  heavy single-page apps still need `PLAYWRIGHT_ENABLED=true`, and paywalled pages will yield
  only the visible teaser.
- **Summary quality follows the model.** A 1.5B model is fast and runs on 8 GB RAM but
  occasionally merges bullets or misses details; point `LLM_MODEL` at a larger model for better
  output — the application code does not change.
- **Cache identity is configuration-based.** Prompt/parser/extraction changes bump the cache
  version, but the server's actual model is not queried. When you switch models behind the same
  endpoint, set `CACHE_PROFILE` (or run `lbt cache clear`), otherwise summaries from the previous
  model are reused until `CACHE_TTL_HOURS` expires.
- **The API is designed for a trusted local network.** There is no authentication or rate
  limiting, and the fetcher accepts arbitrary public URLs (including redirects), so SSRF
  protection is not implemented. The cache admin endpoints and `/article` are also unauthenticated.
  Do not publish ports `8000`/`8080`/`8501` to an untrusted network; put an authenticating proxy
  in front of the API or bind it to `127.0.0.1` if needed.
- **Docker does not include browser binaries.** `PLAYWRIGHT_ENABLED` is `false` in Compose and
  the image is built without Chromium to keep it small; JS-heavy pages work only when you install
  Playwright locally (`uv run playwright install chromium`) or build a custom image. The plain
  HTTP fetch and readability extraction work in Docker.
- **robots.txt is implemented in-house** (wildcards, anchors, longest match, `Crawl-delay`);
  sitemaps and `Request-rate` are not supported. Redirects are followed without re-checking
  `robots.txt` for the redirect target.
- **Jobs run in one API process.** Interrupted jobs are marked failed on restart; history is persisted. RSS scheduling also assumes one API process.
- **Summary length is a maximum.** `short`/`medium`/`long` cap the result to 80/160/300 words, including title; the model may generate less. Translation length can differ. Token counts for input chunks are estimates.
- **YouTube captions** require a public Russian or English transcript; availability depends on YouTube.
- **One process, one SQLite file.** Fine for a demo/deployment on a single host; multiple
  replicas would need a shared cache or sticky routing.

## License

See [LICENSE](LICENSE).
