"""Application settings, populated exclusively from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LogFormat = Literal["json", "console"]


class Settings(BaseSettings):
    """Runtime configuration.

    Every field can be overridden with an environment variable of the same name
    in upper case (e.g. ``llm_model`` -> ``LLM_MODEL``); a ``.env`` file is read
    when present. No model, endpoint or credential is hardcoded outside the
    defaults below.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM (OpenAI-compatible HTTP API) ---
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5:1.5b"
    llm_api_key: str = "not-needed"
    llm_timeout_seconds: float = Field(default=120.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    max_concurrency: int = Field(default=4, ge=1, le=64)

    # --- Cache ---
    cache_dir: Path = Path(".cache")
    cache_ttl_hours: int = Field(default=24, ge=1)
    #: Extra namespace for cache keys. Set it when switching to a different
    #: model behind the same endpoint (the server's model id is not queried).
    cache_profile: str = ""

    # --- Fetching ---
    fetch_user_agent: str = "lbt/0.1 (+https://github.com/Defenser1337/link-brief-translator)"
    fetch_timeout_seconds: float = Field(default=20.0, gt=0)
    fetch_max_retries: int = Field(default=2, ge=0, le=10)
    fetch_max_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    robots_cache_ttl_seconds: int = Field(default=3600, ge=0)
    respect_robots: bool = True
    playwright_enabled: bool = False
    playwright_timeout_seconds: float = Field(default=30.0, gt=0)

    # --- Daily RSS digests ---
    rss_hour: int = Field(default=8, ge=0, le=23)
    rss_timezone: str = "UTC"

    # --- Logging ---
    log_level: str = "INFO"
    log_format: LogFormat = "json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached)."""
    return Settings()
