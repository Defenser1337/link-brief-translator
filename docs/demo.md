# Demo script

A ten-minute walkthrough for the project presentation. Rehearse once end-to-end on the
presentation machine; the numbers below are targets, not guarantees.

## Prerequisites

- A model file (`qwen2.5-1.5b-instruct-q4_k_m.gguf`, ~1 GB) in `models/model.gguf`, **or** a
  model server already running on the host (Ollama on `:11434`, llama.cpp on `:8080`).
- Docker with compose, and a warm page cache (`lbt cache stats` shows entries) so the first
  request does not wait for a cold model.
- Terminal with a large font, browser at `http://localhost:8501`.

## Flow

1. **Start the stack** (~30 s)

   ```bash
   docker compose --profile local-model up --build
   ```

   While it builds, mention the architecture: fetch → clean → chunk → strategy → cache →
   background job → export.

2. **Health check** — show that the model is configured, not hardcoded:

   ```bash
   curl -s http://localhost:8000/health | python -m json.tool
   ```

3. **UI: batch of links** (~2 min) — paste two URLs, choose language `ru`, length `short`,
   strategy `auto`, and submit. Show the job history, per-URL status, chunk progress and the
   Markdown/JSON download buttons.

4. **CLI: long article** (~2 min) — `map-reduce` on a longer page:

   ```bash
   lbt summarize https://en.wikipedia.org/wiki/Information_retrieval \
     --lang ru --length short --strategy map-reduce
   ```

5. **Cache hit** (~1 s) — repeat the same command (or `lbt cache stats`) and show that the
   second call returns immediately with an increased hit count.

6. **Export and API contract** (~1 min) — show a completed job's Markdown export and the
   OpenAPI page at `http://localhost:8000/docs`.

7. **RSS digest** (~1 min) — add a feed in the UI, press "Create digest now" and open the
   resulting job; note that `RSS_HOUR`/`RSS_TIMEZONE` schedule the same flow daily.

8. **API failure path** (~5 s) — show clean error mapping:

   ```bash
   curl -s -o /dev/null -w '%{http_code}\n' \
     -X POST http://localhost:8000/summarize \
     -H 'Content-Type: application/json' -d '{"url":"not-a-url"}'
   # 422 from request validation; domain errors map to 400/403/422/502/503
   ```

9. **Wrap up** — tests (`246 passed`, coverage `93 %`), Ruff/mypy, CI matrix, Docker image,
   one `docker compose up` to reproduce. Mention the remaining evaluation run if its
   final 50-article report is not yet in the repository.

## Rehearsal checklist

- [ ] Model loads and `/health` reports the expected model id.
- [ ] UI reaches the API (`LBT_API_URL` correct inside compose).
- [ ] Cold `map-reduce` run finishes well inside the demo slot; if not, use a shorter article.
- [ ] Cache-hit step is actually a hit (do not clear the cache right before the demo).
- [ ] Batch job finishes and both export formats download.
- [ ] Error step returns 422/502 quickly, without a traceback on screen.
- [ ] Terminal and browser font sizes are readable from the back of the room.

## Fallback plan

If the model or network fails during the demo:

1. Show the pre-recorded run (keep a terminal log or a short screen recording).
2. Run the test suite (`uv run pytest -m "not slow"`) — it needs no model or network.
3. Walk through `docs/architecture.md` and the ADRs instead of a live request.

Reset between rehearsals:

```bash
docker compose down            # keeps the cache volume
lbt cache clear                # drop cached articles/summaries
```
