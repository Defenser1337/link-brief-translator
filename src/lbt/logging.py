"""Structured JSON logging (structlog) with per-request correlation ids."""

from __future__ import annotations

import logging
import sys
import uuid
from typing import Any, TextIO

import structlog
from structlog.types import Processor

from lbt.config import LogFormat, Settings, get_settings

_CORRELATION_ID_KEY = "correlation_id"


def new_correlation_id() -> str:
    """Return a fresh correlation id."""
    return uuid.uuid4().hex


def bind_correlation_id(correlation_id: str | None = None) -> str:
    """Bind a correlation id to the current context (and return it).

    Every log event emitted afterwards in the same context carries the id, which
    is what makes a request traceable across fetch -> clean -> LLM calls.
    """
    cid = correlation_id or new_correlation_id()
    structlog.contextvars.bind_contextvars(**{_CORRELATION_ID_KEY: cid})
    return cid


def clear_correlation_id() -> None:
    """Drop all context-bound values (call at the end of a request)."""
    structlog.contextvars.clear_contextvars()


def _shared_processors() -> list[Processor]:
    return [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]


def configure_logging(
    settings: Settings | None = None,
    *,
    level: str | None = None,
    fmt: LogFormat | None = None,
    stream: TextIO | None = None,
) -> None:
    """Configure structlog and the stdlib root logger.

    ``json`` is meant for production (one JSON object per line); ``console`` is
    the readable variant for local development. Logs go to stdout by default;
    the CLI passes stderr so machine-readable command output stays clean.
    """
    settings = settings or get_settings()
    level = (level or settings.log_level).upper()
    fmt = fmt or settings.log_format
    level_value = logging.getLevelNamesMapping().get(level)
    if level_value is None:
        raise ValueError(f"Unknown log level: {level!r}")

    renderer: Processor = (
        structlog.processors.JSONRenderer()
        if fmt == "json"
        else structlog.dev.ConsoleRenderer(colors=(stream or sys.stdout).isatty())
    )

    structlog.configure(
        processors=[
            *_shared_processors(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level_value),
        # file=None -> always write to the *current* sys.stdout (test capture friendly).
        logger_factory=structlog.PrintLoggerFactory(file=stream),
        cache_logger_on_first_use=True,
    )

    logging.basicConfig(
        format="%(message)s", stream=stream or sys.stdout, level=level_value, force=True
    )


def get_logger(name: str | None = None, **initial_values: Any) -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name, **initial_values)
    return logger
