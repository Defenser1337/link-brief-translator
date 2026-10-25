# Demo script

A five-minute walkthrough for the project presentation. Rehearse once end-to-end on the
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

   While it builds, mention the architecture: fetch → clean → chunk → strategy → cache.

2. **Health check** — show that the model is configured, not hardcoded:

   ```bash
   curl -s http://localhost:8000/health | python -m json.tool
   ```

3. **UI: short article** (~15 s) — paste a Wikipedia URL, language `ru`, strategy `auto`.
   Point out the structured result (title / TLDR / bullets) and the translation.

4. **CLI: long article** (~60 s) — `map-reduce` on a longer page:

   ```bash
   lbt summarize https://en.wikipedia.org/wiki/Information_retrieval \
     --lang ru --strategy map-reduce
   ```

5. **Cache hit** (~1 s) — repeat the same command (or `lbt cache stats`) and show that the
   second call returns immediately with an increased hit count.

6. **API failure path** (~5 s) — show clean error mapping:

   ```bash
   curl -s -o /dev/null -w '%{http_code}\n' \
     -X POST http://localhost:8000/summarize \
     -H 'Content-Type: application/json' -d '{"url":"not-a-url"}'
   # 422 from request validation; domain errors map to 400/403/422/502/503
   ```

7. **Wrap up** — tests (`230 passed`, coverage `94 %`), CI matrix, Docker image, one
   `docker compose up` to reproduce.

## Rehearsal checklist

- [ ] Model loads and `/health` reports the expected model id.
- [ ] UI reaches the API (`LBT_API_URL` correct inside compose).
- [ ] Cold `map-reduce` run finishes well inside the demo slot; if not, use a shorter article.
- [ ] Cache-hit step is actually a hit (do not clear the cache right before the demo).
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
