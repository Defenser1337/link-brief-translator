"""Structured logging setup."""

from __future__ import annotations

import json

import pytest

from lbt.logging import (
    bind_correlation_id,
    clear_correlation_id,
    configure_logging,
    get_logger,
    new_correlation_id,
)


def test_new_correlation_id_is_unique() -> None:
    assert new_correlation_id() != new_correlation_id()


def test_bind_and_clear_correlation_id() -> None:
    cid = bind_correlation_id("fixed-id")
    assert cid == "fixed-id"
    clear_correlation_id()


def test_json_output_contains_correlation_id(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(fmt="json", level="INFO")
    bind_correlation_id("trace-123")
    try:
        get_logger("test.json.unique").info("fetch.done", url="https://ex.com", status=200)
    finally:
        clear_correlation_id()

    line = capsys.readouterr().out.strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["event"] == "fetch.done"
    assert payload["correlation_id"] == "trace-123"
    assert payload["status"] == 200
    assert payload["level"] == "info"
    assert "timestamp" in payload


def test_console_output_is_human_readable(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(fmt="console", level="INFO")
    get_logger("test.console.unique").info("hello", answer=42)
    out = capsys.readouterr().out
    assert "hello" in out
    assert "answer=42" in out


def test_unknown_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown log level"):
        configure_logging(level="NOT-A-LEVEL")
