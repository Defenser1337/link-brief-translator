# Проверка соответствия теме № 5 и общим требованиям

Дата проверки: **16 ноября 2026 года**. Проверялась рабочая копия репозитория
`Defenser1337/link-brief-translator` (ветка `main`, HEAD `dbb4ed6` плюс
незакоммиченные доработки). Тема: «Суммаризация и перевод статей по URL».

## Краткий вывод

Функционально тема закрыта в рабочей копии: есть загрузка URL и списков URL,
robots.txt, извлечение текста, очистка, чанкинг, три стратегии суммаризации,
перевод, SQLite-кэш, фоновые задачи, экспорт, Streamlit-UI с прогрессом и
историей, YouTube-транскрипты, RSS-дайджест, скрипты оценки/бенчмарка и
**завершённая оценка на 50 статьях Gazeta**. Инженерные требования (uv, pytest,
Ruff, mypy, pre-commit, CI, Docker, JSON-логи, README) также выполнены.

Для сдачи **не хватает двух внешних артефактов**, а не кода:

1. Незакоммиченные изменения не находятся в `main` на GitHub.
2. Опубликованный Docker-образ `defenser1337/link-brief-translator:v1.0.0`
   собран из старого коммита и не содержит `jobs.py`, `rss.py`, YouTube-адаптера
   и новых полей API. Нужны пересборка и публикация финального тега.

Оценка завершена: 150 строк, ошибок нет; отчёт —
`docs/evaluation-report.md`, сырые данные — `evaluation/gazeta-50.json`.

Отдельно: `docs/requirements-audit.md` раньше содержал исторический срез
состояния «до доработок». Этот файл заменён актуальной проверкой.

## Общие требования

| Требование | Статус | Подтверждение |
|---|---|---|
| Публичный GitHub-репозиторий и история коммитов | Есть, но `main` отстаёт | `https://github.com/Defenser1337/link-brief-translator` публичен; в рабочей копии есть осмысленные коммиты, но доработки после `dbb4ed6` не закоммичены. |
| `pyproject.toml`, uv и lock-файл | Есть | `uv.lock` присутствует; `uv sync --locked` используется в CI и Docker. |
| Удобный CLI | Есть | `lbt summarize <url> --lang ru --length short`, `article`, `translate`, `cache`, `serve`. |
| pytest, фикстуры, параметризация, моки HTTP/LLM | Есть | `tests/unit`, `tests/integration`; `MockTransport`/respx, fake pipeline, scripted LLM, параметризованные тесты ошибок. |
| Покрытие бизнес-логики ≥ 70 % | Есть | Локальный прогон: **246 passed, 1 deselected**, покрытие **93,35 %** (branch coverage; UI исключён настройкой). |
| Ruff lint + format | Есть | `ruff check .` — all checks passed; `ruff format --check .` — 74 files formatted. |
| mypy/pyright | Есть | Strict mypy: `Success: no issues found in 38 source files`. |
| pre-commit | Есть | Ruff, mypy и базовые hygiene-хуки в `.pre-commit-config.yaml`. |
| GitHub Actions: тесты и Docker build | Есть | `ci.yml` — lint, mypy, pytest на Python 3.11/3.12; `docker.yml` — build/push. Зелёный прогон для финального `main` нужно проверить после push. |
| Структурированные JSON-логи | Есть для кода приложения | structlog + JSONRenderer, без `print()` в `src/` и `scripts/`; сторонние/access-логи uvicorn полностью JSON не гарантируют. |
| Dockerfile и Compose v2 | Есть | Multi-stage, non-root, healthcheck, `api` + `ui` + опциональный `llama-server`; `docker compose config --quiet` проходит. |
| README: задача, архитектура, ADR, запуск, ограничения | Есть | README, `docs/architecture.md`, `docs/demo.md`; одна команда запуска: `docker compose --profile local-model up --build`. |
| OpenAI-compatible HTTP API, настройки через env | Есть | `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`; тот же клиент работает с Ollama, llama.cpp, vLLM и облаком. |
| CPU и RAM ≤ 24 ГБ | Предусмотрено | Qwen2.5-1.5B Q4 на CPU; реальный прогон ниже выполнялся на локальном llama.cpp. Пиковое потребление RAM не измерялось. |
| Настоящая модель только в slow-тестах | Есть | `@pytest.mark.slow` + `LBT_E2E=1`; обычный прогон без модели. |
| Docker Hub | Образ есть, но устарел | `defenser1337/link-brief-translator:v1.0.0` доступен публично, но собран 02.11.2026 из старого кода. Финальный образ нужно пересобрать и опубликовать. |

## Требования темы № 5

| Требование | Статус | Где реализовано / замечание |
|---|---|---|
| Один URL | Есть | `POST /summarize`, CLI, UI. |
| Список URL и фоновая задача | Есть | `POST /jobs` принимает 1–50 URL и сразу возвращает ID; обработка идёт в `asyncio`-задаче. |
| `GET /jobs/{id}`: статус, результат, прогресс | Есть | Статусы `queued/running/completed/failed`, результат и ошибка по каждой ссылке, `stage`, `chunks_completed/chunks_total`. |
| `GET /jobs/{id}/export?format=md\|json` | Есть | Markdown/JSON, `Content-Disposition`, 404 для неизвестной задачи, 409 для незавершённой. |
| История задач | Есть | `GET /jobs`, SQLite `CACHE_DIR/jobs.sqlite3`; незавершённые задачи помечаются failed после рестарта. |
| Краткое содержание заданной длины | Есть | `length=short|medium|long` → 80/160/300 слов; ограничение применяется и после ответа модели, а не только в промпте. |
| Перевод на выбранный язык | Есть | Перевод резюме и опционально полного текста; длинный текст режется на чанки. |
| Qwen2.5-1.5B/3B через HTTP | Есть | Модель и endpoint задаются только через env; в Compose по умолчанию Qwen2.5-1.5B Q4. |
| Асинхронная загрузка httpx | Есть | `fetch/http_fetcher.py`: async, timeout, retries, лимит размера. |
| Проверка robots.txt | Есть, но не `urllib.robotparser` | Собственный парсер `fetch/robots.py` поддерживает `Allow`/`Disallow`, `*`, `$`, `Crawl-delay` и кэш по origin. Функционально шире библиотеки; отличие от буквальной формулировки темы раскрыто в README. |
| Извлечение основного текста | Есть | `readability-lxml` + преобразование DOM в абзацы. |
| Playwright для JS-страниц | Есть, опционально | Fallback включается `PLAYWRIGHT_ENABLED=true`; в стандартный Docker-образ Chromium не входит. |
| SQLite-кэш по хешу URL с TTL | Есть | Три слоя: статья (URL), резюме (хеш текста + опции), перевод (хеш резюме + язык). |
| Regex-очистка и чанкинг по абзацам | Есть | `clean/cleaner.py`, `chunk/chunker.py`; границы предложений и абзацев, overlap, эвристический подсчёт токенов. |
| Подсчёт токенов | Эвристика | `max(слов, ceil(символов/4))`, без токенизатора конкретной модели. Это документированное ограничение, а не точный подсчёт. |
| Стратегии single-shot / map-reduce / refine | Есть | `strategies/`, авто-выбор по размеру текста. |
| Параллельный map через `asyncio.gather` | Есть | `map_reduce.py`; параллельность ограничена семафором LLM-клиента. |
| Перевод отдельным шагом с разбиением | Есть | `Translator.translate_document()`; чанки переводятся параллельно, резюме переводится как единый JSON-документ. |
| Streamlit: поле для списка ссылок | Есть | Многострочное `st.text_area`, одна ссылка на строку. |
| Streamlit: длина, язык, стратегия | Есть | Выбор языка резюме и перевода, `short/medium/long`, стратегия, число bullets. |
| Streamlit: прогресс по чанкам | Есть | Периодический опрос `/jobs`, `stage` и progress bar по `chunks_completed/chunks_total`. |
| Streamlit: история задач | Есть | Список задач из `GET /jobs`, повторное открытие результата, скачивание экспорта. |
| Habr / Wikipedia / arXiv | Поддерживаются как обычные HTML-страницы | Отдельных адаптеров нет и не требуется; проверен Wikipedia. Набор сохранённых HTML-фикстур ограничен одним `tests/fixtures/article.html`. |
| YouTube-транскрипты | Есть | `youtube-transcript-api`, нормализация video ID, ошибки недоступного транскрипта. |
| Тесты на сохранённых HTML | Частично | Есть фикстура Wikipedia-подобной страницы и сквозной тест extract → clean → chunk → summarize. Отдельных фикстур Habr/arXiv нет. |
| Замер последовательной и параллельной обработки | Есть | `scripts/benchmark.py`, `evaluation/benchmark.json`: реальные 3 повтора, 1 vs 4 одновременных вызова, speedup ≈ 1,07 на CPU. |
| Оценка на 50 статьях Gazeta | **Есть** | `evaluation/gazeta-50.json`: 50 статей × 3 стратегии = 150 строк, ошибок 0; ROUGE-L: single-shot 0.144, map-reduce 0.130, refine 0.134; отчёт `docs/evaluation-report.md`. |
| ROUGE-L через rouge-score | Есть | `scripts/evaluate.py`, Unicode-токенизатор; результаты в JSON и отчёте. |
| Сходство эмбеддингов с эталоном | Есть | OpenAI-compatible `/v1/embeddings`, `multilingual-e5-small-q4`, cosine similarity. |
| FastAPI + Streamlit + Docker Compose | Есть | Подтверждено запуском. |
| RSS + ежедневный дайджест, APScheduler | Есть | `rss.py`, таблицы feeds/seen/digests, cron `RSS_HOUR` в `RSS_TIMEZONE`; ручной запуск из UI и API. |

## Что фактически проверено

| Проверка | Результат |
|---|---|
| `pytest -m 'not slow' --cov` | **246 passed, 1 deselected**, 5,01 с; coverage **93,35 %**. |
| `ruff check .` | Успешно. |
| `ruff format --check .` | Успешно, 74 файла. |
| `mypy` | Успешно, 38 исходных файлов. |
| `docker compose config --quiet` (обычный и `--profile local-model`) | Успешно. |
| Реальный запуск API с локальным llama.cpp и Qwen2.5-1.5B Q4 | `POST /jobs` → `queued/running/completed`; 11 чанков, reduce, перевод; `GET /jobs/{id}` отдал результат; `export?format=md` вернул Markdown с `Content-Disposition`. |
| Оценка 50 статей Gazeta | **150/150 строк**, ошибок 0; single-shot ROUGE-L 0.144 / cosine 0.954, map-reduce 0.130 / 0.952, refine 0.134 / 0.952. |
| Проверка импортов | `import lbt.jobs` ранее падал из-за циклического импорта; исправлено в рабочей копии. |
| Публичность GitHub | Репозиторий публичен (HTTP 200), но `main` не содержит последних изменений. |
| Docker Hub | Тег `v1.0.0` публичен (HTTP 200), но это старый образ. |

## Оставшиеся действия до сдачи

1. Закоммитить и запушить рабочую копию в `main`, дождаться зелёного CI.
2. Пересобрать Docker-образ из финального `main`, опубликовать новый тег
   (например, `v1.1.0` или `latest` с digest) и проверить `docker pull` + запуск
   на чистой машине.
3. Обновить README/демо, если после оценки изменятся цифры или ограничения.
4. По возможности добавить сохранённые HTML-фикстуры Habr/arXiv и тест всей
   цепочки, чтобы буквально закрыть пункт «тесты на сохранённых HTML».

## Известные отличия от буквальной формулировки темы

- `robots.txt` реализован собственным парсером, а не `urllib.robotparser`.
- Каталоги называются `clean/`, `chunk/`, `strategies/`, а не `text/`, `summarize/`;
  обязанности разделены, поведение соответствует теме.
- Токены считаются эвристикой, а не токенизатором выбранной модели.
- Playwright выключен в Docker-образе; JS-страницы требуют отдельной сборки.
- API рассчитан на доверенную локальную сеть: нет аутентификации, rate limiting
  и SSRF-защиты. Это описано в README.
