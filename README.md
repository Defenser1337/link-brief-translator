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

Under active development — see [PROJECT.md](PROJECT.md) (local) for the full plan.

| Layer | State |
|---|---|
| Bootstrap, CI, pre-commit | done |
| Config (env only), structured logging | done |
| Fetch: robots.txt, HTTP, extraction, JS fallback | done |
| Cleaning (regex) and token-aware chunking | done |
| LLM client and summarization strategies | in progress |
| Cache, pipeline, API, CLI, UI, Docker | planned |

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
uv run pytest                        # tests (unit + integration, mocked)
uv run pytest -m slow                # integration tests with a real compact model
uv run pytest --cov                  # coverage (gate: 70%)
```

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
└── fetch/
    ├── robots.py    # robots.txt parser + per-origin cache
    ├── http_fetcher.py  # async httpx fetcher (retries, limits)
    ├── browser_fetcher.py  # Playwright fallback
    ├── extract.py   # readability + HTML -> text
    └── fallback.py  # thin-page detection and fetch chain
```

## License

See [LICENSE](LICENSE).
