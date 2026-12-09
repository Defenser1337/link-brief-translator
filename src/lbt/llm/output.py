"""Parsing the model's summary output.

The model is asked for JSON, but small local models sometimes wrap it in markdown
fences, return slightly different key names, or ignore the format entirely. The
parser accepts fenced JSON and common key aliases, and keeps a plain-text fallback
for answers that clearly are not JSON. JSON-looking output that cannot be parsed
is rejected with :class:`~lbt.errors.LLMError` instead of being shown to the user
as a title or summary.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from lbt.errors import LLMError

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_TITLE_KEYS = ("title", "heading", "headline")
_TLDR_KEYS = ("tldr", "summary", "abstract", "short_summary", "overview")
_BULLET_KEYS = ("bullets", "key_points", "keypoints", "points", "takeaways", "highlights")


@dataclass(frozen=True, slots=True)
class Summary:
    """Structured summary produced by a strategy."""

    title: str
    tldr: str
    bullets: tuple[str, ...]
    raw: str

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "tldr": self.tldr, "bullets": list(self.bullets)}

    def as_text(self) -> str:
        """Render as markdown (used by the CLI and the translation step)."""
        parts: list[str] = []
        if self.title:
            parts.append(f"# {self.title}")
        if self.tldr:
            parts.append(self.tldr)
        if self.bullets:
            parts.append("\n".join(f"- {bullet}" for bullet in self.bullets))
        return "\n\n".join(parts)


def _strip_fences(text: str) -> str:
    match = _FENCE_RE.match(text)
    return match.group(1) if match else text


def _find_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _looks_like_json(text: str) -> bool:
    """Return whether ``text`` was clearly meant to be a JSON answer."""
    candidate = text.lstrip()
    if candidate.startswith(("{", "[")):
        return True
    return "{" in candidate and any(
        f'"{key}"' in candidate for key in (*_TITLE_KEYS, *_TLDR_KEYS, *_BULLET_KEYS)
    )


def _first_str(payload: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _bullets(payload: dict[str, Any]) -> tuple[str, ...]:
    for key in _BULLET_KEYS:
        value = payload.get(key)
        if isinstance(value, list):
            return tuple(
                _BULLET_PREFIX_RE.sub("", str(item)).strip() for item in value if str(item).strip()
            )
        if isinstance(value, str) and value.strip():
            return tuple(
                _BULLET_PREFIX_RE.sub("", line).strip()
                for line in value.splitlines()
                if line.strip()
            )
    return ()


def parse_summary(text: str, *, max_bullets: int | None = None) -> Summary:
    """Parse a model answer into a :class:`Summary`.

    JSON answers (optionally fenced or surrounded by prose) are parsed strictly:
    malformed JSON or an object without summary fields raises
    :class:`~lbt.errors.LLMError` instead of leaking the raw model output into the
    title/summary. Non-JSON answers still use the plain-text fallback.

    ``max_bullets`` enforces the requested bullet limit after parsing. Small
    models regularly ignore the prompt limit, so the domain result (and the
    ``raw`` text reused by translation/cache) is capped here.
    """
    raw = text.strip()
    body = _strip_fences(raw)
    payload = _find_json_object(body)

    if payload is not None:
        title = _first_str(payload, _TITLE_KEYS)
        tldr = _first_str(payload, _TLDR_KEYS)
        bullets = _bullets(payload)
        if title or tldr or bullets:
            return _limit_bullets(Summary(title, tldr, bullets, raw), max_bullets)
        raise LLMError("Model returned JSON without a usable title, tldr or bullets")

    if _looks_like_json(body):
        raise LLMError("Model returned malformed JSON instead of the requested summary")

    lines = [line.strip() for line in body.splitlines() if line.strip()]
    bullet_lines = tuple(
        _BULLET_PREFIX_RE.sub("", line).strip() for line in lines if _is_bullet(line)
    )
    plain_lines = [line for line in lines if not _is_bullet(line)]

    title = plain_lines[0].lstrip("# ").strip() if plain_lines else ""
    tldr = " ".join(plain_lines[1:]).strip() if len(plain_lines) > 1 else ""
    return _limit_bullets(
        Summary(title, tldr or title, bullet_lines, raw),
        max_bullets,
    )


def _limit_bullets(summary: Summary, max_bullets: int | None) -> Summary:
    """Return ``summary`` with at most ``max_bullets`` bullets."""
    if max_bullets is None or len(summary.bullets) <= max_bullets:
        return summary

    bullets = summary.bullets[: max(0, max_bullets)]
    raw = json.dumps(
        {"title": summary.title, "tldr": summary.tldr, "bullets": list(bullets)},
        ensure_ascii=False,
    )
    return Summary(title=summary.title, tldr=summary.tldr, bullets=bullets, raw=raw)


def _is_bullet(line: str) -> bool:
    return bool(_BULLET_PREFIX_RE.match(line))
