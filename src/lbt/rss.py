"""Daily RSS digest scheduling backed by the jobs database."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any

import feedparser  # type: ignore[import-untyped]
import httpx
from apscheduler.schedulers.asyncio import AsyncIOScheduler  # type: ignore[import-untyped]

from lbt.jobs import JobManager
from lbt.logging import get_logger
from lbt.urls import normalize_url

logger = get_logger(__name__)


class RSSService:
    def __init__(self, jobs: JobManager, hour: int = 8, timezone: str = "UTC") -> None:
        self.jobs = jobs
        self.db = jobs.db
        self.db.execute("CREATE TABLE IF NOT EXISTS rss_feeds (url TEXT PRIMARY KEY)")
        self.db.execute("CREATE TABLE IF NOT EXISTS rss_seen (url TEXT PRIMARY KEY)")
        self.db.execute("CREATE TABLE IF NOT EXISTS rss_digests (created_at TEXT, job_id TEXT)")
        self.db.commit()
        self.scheduler = AsyncIOScheduler(timezone=timezone)
        self.scheduler.add_job(self.run_digest, "cron", hour=hour, minute=0, id="daily-digest")
        self.scheduler.start()

    def feeds(self) -> list[str]:
        return [row[0] for row in self.db.execute("SELECT url FROM rss_feeds ORDER BY url")]

    def add(self, url: str) -> str:
        url = normalize_url(url)
        self.db.execute("INSERT OR IGNORE INTO rss_feeds VALUES (?)", (url,))
        self.db.commit()
        return url

    def remove(self, url: str) -> None:
        self.db.execute("DELETE FROM rss_feeds WHERE url=?", (normalize_url(url),))
        self.db.commit()

    def digests(self) -> list[dict[str, str]]:
        rows = self.db.execute(
            "SELECT created_at, job_id FROM rss_digests ORDER BY rowid DESC LIMIT 100"
        )
        return [{"created_at": created, "job_id": job_id} for created, job_id in rows]

    async def run_digest(self) -> dict[str, Any] | None:
        # The latest digest determines whether a previously seen URL needs retry.
        latest: dict[str, str] = {}
        for digest in self.digests():
            previous = self.jobs.get(digest["job_id"])
            if not previous:
                continue
            for item in previous["items"]:
                state = item["status"]
                if previous["status"] == "failed" and state != "completed":
                    state = "failed"
                latest.setdefault(item["url"], state)
        for url, state in latest.items():
            if state == "failed":
                key = hashlib.sha256(url.encode()).hexdigest()
                self.db.execute("DELETE FROM rss_seen WHERE url=?", (key,))
        self.db.commit()
        urls: list[str] = []
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
            for feed in self.feeds():
                try:
                    response = await client.get(feed)
                    response.raise_for_status()
                    if len(response.content) > 5_000_000:
                        raise ValueError("Feed exceeds 5 MB")
                    parsed = feedparser.parse(response.content)
                    if parsed.bozo and not parsed.entries:
                        raise ValueError("Invalid RSS feed")
                    for entry in parsed.entries:
                        if not entry.get("link"):
                            continue
                        try:
                            url = normalize_url(entry["link"])
                        except ValueError:
                            continue
                        key = hashlib.sha256(url.encode()).hexdigest()
                        if (
                            not self.db.execute(
                                "SELECT 1 FROM rss_seen WHERE url=?", (key,)
                            ).fetchone()
                            and url not in urls
                        ):
                            urls.append(url)
                except (httpx.HTTPError, ValueError) as exc:
                    logger.warning("rss.feed_failed", feed=feed, error=str(exc))
        if not urls:
            return None
        urls = urls[:50]
        job = self.jobs.create(urls, {"language": "ru", "length": "short"})
        for url in urls:
            self.db.execute(
                "INSERT OR IGNORE INTO rss_seen VALUES (?)",
                (hashlib.sha256(url.encode()).hexdigest(),),
            )
        self.db.execute(
            "INSERT INTO rss_digests VALUES (?, ?)", (datetime.now(UTC).isoformat(), job["id"])
        )
        self.db.commit()
        return job

    def close(self) -> None:
        self.scheduler.shutdown(wait=False)
