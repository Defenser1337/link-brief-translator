"""SQLite cache: TTL, persistence and key building."""

from __future__ import annotations

from pathlib import Path

import pytest

from lbt.cache import Cache, content_hash, make_key
from lbt.config import Settings


def test_make_key_is_stable_and_namespaced() -> None:
    first = make_key("summary", "text", "ru")
    assert first == make_key("summary", "text", "ru")
    assert first.startswith("summary:")
    assert first != make_key("translation", "text", "ru")
    # different parts must not collide through the separator
    assert make_key("x", "a", "bc") != make_key("x", "ab", "c")


def test_content_hash() -> None:
    assert content_hash("abc") == content_hash("abc")
    assert content_hash("abc") != content_hash("abd")


async def test_set_and_get_json(tmp_path: Path) -> None:
    async with Cache(tmp_path / "cache.sqlite3") as cache:
        await cache.set_json("k", {"a": 1})
        assert await cache.get_json("k") == {"a": 1}
        assert cache.stats.hits == 1
        assert await cache.get_json("missing") is None
        assert cache.stats.misses == 1


async def test_overwrite(tmp_path: Path) -> None:
    async with Cache(tmp_path / "cache.sqlite3") as cache:
        await cache.set("k", "one")
        await cache.set("k", "two")
        entry = await cache.get("k")
        assert entry is not None
        assert entry.value == "two"
        assert await cache.count() == 1


async def test_entries_expire(tmp_path: Path) -> None:
    now = [1000.0]
    async with Cache(
        tmp_path / "cache.sqlite3", default_ttl_seconds=10, clock=lambda: now[0]
    ) as cache:
        await cache.set("k", "v")
        assert await cache.get("k") is not None

        now[0] = 1009.0
        assert await cache.get("k") is not None

        now[0] = 1011.0
        assert await cache.get("k") is None  # expired
        assert await cache.count() == 0  # and removed


async def test_per_entry_ttl_override(tmp_path: Path) -> None:
    now = [0.0]
    async with Cache(
        tmp_path / "cache.sqlite3", default_ttl_seconds=1000, clock=lambda: now[0]
    ) as cache:
        await cache.set("short", "v", ttl_seconds=5)
        now[0] = 6.0
        assert await cache.get("short") is None


async def test_purge_expired(tmp_path: Path) -> None:
    now = [0.0]
    async with Cache(
        tmp_path / "cache.sqlite3", default_ttl_seconds=5, clock=lambda: now[0]
    ) as cache:
        await cache.set("a", "1")
        now[0] = 10.0
        await cache.set("b", "2")
        removed = await cache.purge_expired()
        assert removed == 1
        assert await cache.count() == 1
        assert await cache.get("b") is not None


async def test_clear_and_stats(tmp_path: Path) -> None:
    async with Cache(tmp_path / "cache.sqlite3") as cache:
        await cache.set("a", "1")
        await cache.set("b", "2")
        stats = await cache.refresh_stats()
        assert stats.entries == 2
        assert stats.hit_rate == 0.0

        await cache.get("a")
        stats = await cache.refresh_stats()
        assert stats.hits == 1
        assert stats.hit_rate == 1.0

        await cache.clear()
        assert await cache.count() == 0


async def test_delete(tmp_path: Path) -> None:
    async with Cache(tmp_path / "cache.sqlite3") as cache:
        await cache.set("a", "1")
        await cache.delete("a")
        assert await cache.get("a") is None


async def test_persists_across_reopen(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "cache.sqlite3"
    async with Cache(path) as cache:
        await cache.set("persisted", "value")

    async with Cache(path) as cache:
        entry = await cache.get("persisted")
        assert entry is not None
        assert entry.value == "value"


async def test_from_settings_uses_cache_dir(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, cache_dir=tmp_path / "lbt-cache")
    async with Cache.from_settings(settings) as cache:
        assert cache.path == tmp_path / "lbt-cache" / "cache.sqlite3"
        await cache.set("k", "v")


async def test_entry_fields(tmp_path: Path) -> None:
    now = [50.0]
    async with Cache(tmp_path / "c.sqlite3", default_ttl_seconds=30, clock=lambda: now[0]) as cache:
        await cache.set("k", "v")
        entry = await cache.get("k")

    assert entry is not None
    assert entry.key == "k"
    assert entry.created_at == 50.0
    assert entry.expires_at == 80.0


@pytest.mark.parametrize("path_kind", ["file", "dir"])
async def test_path_kinds(tmp_path: Path, path_kind: str) -> None:
    target = tmp_path / ("cache.sqlite3" if path_kind == "file" else "sub/cache.sqlite3")
    async with Cache(target) as cache:
        assert cache.path == target
        assert target.parent.exists()
