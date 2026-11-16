"""Persistent background jobs for processing lists of articles."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lbt.api.schemas import SummarizeIn, SummarizeOut
from lbt.pipeline import Pipeline


def now() -> str:
    return datetime.now(UTC).isoformat()


class JobManager:
    """Owns jobs within one API process and keeps their results across restarts."""

    def __init__(self, path: Path, pipeline: Pipeline, concurrency: int = 4) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        self.pipeline = pipeline
        self.semaphore = asyncio.Semaphore(concurrency)
        self.tasks: set[asyncio.Task[None]] = set()
        for job in self.list_jobs():
            if job["status"] in ("queued", "running"):
                job["status"] = "failed"
                job["error"] = "Server restarted while the job was running"
                job["updated_at"] = now()
                self.save(job)

    def save(self, job: dict[str, Any]) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO jobs VALUES (?, ?)",
            (job["id"], json.dumps(job, ensure_ascii=False)),
        )
        self.db.commit()

    def get(self, job_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT data FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def list_jobs(self) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT data FROM jobs ORDER BY rowid DESC LIMIT 200").fetchall()
        return [json.loads(row[0]) for row in rows]

    def create(self, urls: list[str], options: dict[str, Any]) -> dict[str, Any]:
        job: dict[str, Any] = {
            "id": uuid.uuid4().hex,
            "status": "queued",
            "created_at": now(),
            "updated_at": now(),
            "options": options,
            "items": [
                {
                    "url": url,
                    "status": "queued",
                    "stage": "queued",
                    "chunks_completed": 0,
                    "chunks_total": 0,
                    "result": None,
                    "error": None,
                }
                for url in urls
            ],
        }
        self.save(job)
        task = asyncio.create_task(self._run(job))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return job

    async def _run(self, job: dict[str, Any]) -> None:
        job["status"] = "running"
        self.save(job)

        async def process(item: dict[str, Any]) -> None:
            async with self.semaphore:
                item["status"] = "running"
                item["stage"] = "fetch"
                self.save(job)

                def progress(stage: str, completed: int, total: int) -> None:
                    item.update(stage=stage, chunks_completed=completed, chunks_total=total)
                    job["updated_at"] = now()
                    self.save(job)

                try:
                    request = SummarizeIn(url=item["url"], **job["options"]).to_request()
                    from dataclasses import replace

                    request = replace(request, progress=progress)
                    result = await self.pipeline.summarize(request)
                    item["result"] = SummarizeOut.from_result(result).model_dump()
                    item["status"] = "completed"
                    item["stage"] = "completed"
                except Exception as exc:
                    item["status"] = "failed"
                    item["stage"] = "failed"
                    item["error"] = str(exc) or type(exc).__name__
                finally:
                    job["updated_at"] = now()
                    self.save(job)

        await asyncio.gather(*(process(item) for item in job["items"]))
        job["status"] = (
            "completed" if any(item["status"] == "completed" for item in job["items"]) else "failed"
        )
        job["updated_at"] = now()
        self.save(job)

    async def close(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.db.close()
