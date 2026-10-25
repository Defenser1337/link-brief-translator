"""URL/content-addressed cache backed by SQLite.

Three kinds of data are cached, with independent keys:

* **articles** — extracted title/text keyed by normalized URL (TTL-limited);
* **summaries** — keyed by the SHA-256 of the article text plus language and
  strategy options, so a changed article automatically misses the cache;
* **translations** — keyed by the SHA-256 of the summary text plus the target
  language.

SQLite keeps the cache dependency-free and durable across restarts. Access is
serialized with an ``asyncio.Lock`` and executed in a worker thread so the event
loop is never blocked by disk I/O.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lbt.config import Settings, get_settings
from lbt.logging import get_logger

logger = get_logger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_expires_at ON cache(expires_at);
"""

_DB_FILENAME = "cache.sqlite3"


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """A non-expired cache record."""

    key: str
    value: str
    created_at: float
    expires_at: float

    def as_json(self) -> Any:
        return json.loads(self.value)


@dataclass(slots=True)
class CacheStats:
    """Hit/miss counters and current entry count."""

    hits: int = 0
    misses: int = 0
    entries: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def make_key(namespace: str, *parts: str) -> str:
    """Build a stable cache key from a namespace and its parts."""
    digest = hashlib.sha256("\x1f".join((namespace, *parts)).encode())
    return f"{namespace}:{digest.hexdigest()}"


def content_hash(text: str) -> str:
    """SHA-256 of ``text`` (used for content-addressed keys)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Cache:
    """Async facade over a SQLite key/value store with TTLs."""

    def __init__(
        self,
        path: Path | str,
        *,
        default_ttl_seconds: int = 24 * 3600,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._default_ttl = default_ttl_seconds
        self._clock = clock
        self._lock = asyncio.Lock()
        self._stats = CacheStats()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> Cache:
        """Create the cache at ``CACHE_DIR/cache.sqlite3``."""
        settings = settings or get_settings()
        return cls(
            settings.cache_dir / _DB_FILENAME,
            default_ttl_seconds=settings.cache_ttl_hours * 3600,
        )

    @property
    def path(self) -> Path:
        return self._path

    @property
    def stats(self) -> CacheStats:
        return self._stats

    # --- public API ------------------------------------------------------
    async def get(self, key: str) -> CacheEntry | None:
        """Return a cached entry if present and not expired."""
        async with self._lock:
            row = await asyncio.to_thread(self._select, key)
            now = self._clock()
            if row is None:
                self._stats.misses += 1
                logger.debug("cache.miss", key=key)
                return None
            if float(row["expires_at"]) <= now:
                await asyncio.to_thread(self._delete, key)
                self._stats.misses += 1
                logger.debug("cache.expired", key=key)
                return None

            self._stats.hits += 1
            logger.debug("cache.hit", key=key)
            return CacheEntry(
                key=key,
                value=str(row["value"]),
                created_at=float(row["created_at"]),
                expires_at=float(row["expires_at"]),
            )

    async def set(self, key: str, value: str, *, ttl_seconds: int | None = None) -> None:
        """Store ``value`` under ``key`` (overwriting any previous value)."""
        now = self._clock()
        ttl = self._default_ttl if ttl_seconds is None else ttl_seconds
        async with self._lock:
            await asyncio.to_thread(self._upsert, key, value, now, now + ttl)
        logger.debug("cache.set", key=key, ttl=ttl, chars=len(value))

    async def set_json(self, key: str, value: Any, *, ttl_seconds: int | None = None) -> None:
        """Store a JSON-serializable value."""
        await self.set(key, json.dumps(value, ensure_ascii=False), ttl_seconds=ttl_seconds)

    async def get_json(self, key: str) -> Any | None:
        """Return a JSON value, or ``None`` on a miss."""
        entry = await self.get(key)
        return None if entry is None else entry.as_json()

    async def delete(self, key: str) -> None:
        """Remove one entry."""
        async with self._lock:
            await asyncio.to_thread(self._delete, key)

    async def purge_expired(self) -> int:
        """Delete all expired entries and return how many were removed."""
        async with self._lock:
            now = self._clock()
            return await asyncio.to_thread(self._purge, now)

    async def clear(self) -> None:
        """Remove every entry."""
        async with self._lock:
            await asyncio.to_thread(self._clear)
        logger.info("cache.cleared", path=str(self._path))

    async def count(self) -> int:
        """Number of stored entries (including expired ones)."""
        async with self._lock:
            return await asyncio.to_thread(self._count)

    async def refresh_stats(self) -> CacheStats:
        """Return stats with an up-to-date entry count."""
        entries = await self.count()
        return CacheStats(hits=self._stats.hits, misses=self._stats.misses, entries=entries)

    async def aclose(self) -> None:
        """Close the underlying connection."""
        async with self._lock:
            await asyncio.to_thread(self._conn.close)

    async def __aenter__(self) -> Cache:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    # --- synchronous helpers (run in a worker thread) --------------------
    def _select(self, key: str) -> sqlite3.Row | None:
        cursor = self._conn.execute(
            "SELECT key, value, created_at, expires_at FROM cache WHERE key = ?", (key,)
        )
        row: sqlite3.Row | None = cursor.fetchone()
        return row

    def _upsert(self, key: str, value: str, created_at: float, expires_at: float) -> None:
        self._conn.execute(
            "INSERT INTO cache (key, value, created_at, expires_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
            "created_at = excluded.created_at, expires_at = excluded.expires_at",
            (key, value, created_at, expires_at),
        )
        self._conn.commit()

    def _delete(self, key: str) -> None:
        self._conn.execute("DELETE FROM cache WHERE key = ?", (key,))
        self._conn.commit()

    def _purge(self, now: float) -> int:
        cursor = self._conn.execute("DELETE FROM cache WHERE expires_at <= ?", (now,))
        self._conn.commit()
        return int(cursor.rowcount or 0)

    def _clear(self) -> None:
        self._conn.execute("DELETE FROM cache")
        self._conn.commit()

    def _count(self) -> int:
        cursor = self._conn.execute("SELECT COUNT(*) AS n FROM cache")
        row = cursor.fetchone()
        return int(row["n"]) if row is not None else 0
