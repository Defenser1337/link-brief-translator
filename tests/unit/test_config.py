"""Environment-driven configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from lbt.config import Settings, get_settings


def test_defaults_are_local_first() -> None:
    settings = Settings(_env_file=None)
    assert settings.llm_base_url.startswith("http")
    assert settings.llm_model
    assert settings.playwright_enabled is False
    assert settings.respect_robots is True
    assert settings.cache_dir == Path(".cache")


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://llm.internal:8080/v1")
    monkeypatch.setenv("LLM_MODEL", "some/model")
    monkeypatch.setenv("PLAYWRIGHT_ENABLED", "true")
    monkeypatch.setenv("MAX_CONCURRENCY", "2")

    settings = Settings(_env_file=None)
    assert settings.llm_base_url == "http://llm.internal:8080/v1"
    assert settings.llm_model == "some/model"
    assert settings.playwright_enabled is True
    assert settings.max_concurrency == 2


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


def test_invalid_values_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_CONCURRENCY", "0")
    with pytest.raises(ValueError):
        Settings(_env_file=None)
