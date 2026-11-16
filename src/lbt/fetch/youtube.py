"""Fetch YouTube transcripts as article HTML."""

from __future__ import annotations

import asyncio
import html
import re
from urllib.parse import parse_qs, urlsplit

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import YouTubeTranscriptApiException

from lbt.errors import FetchError
from lbt.fetch.base import Fetcher, FetchResult
from lbt.fetch.robots import RobotsChecker


def video_id(url: str) -> str | None:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host in ("youtu.be", "www.youtu.be"):
        candidate = parts.path.strip("/").split("/")[0]
    elif host in ("youtube.com", "www.youtube.com", "m.youtube.com"):
        segments = parts.path.strip("/").split("/")
        if segments[0] in ("shorts", "embed", "live") and len(segments) > 1:
            candidate = segments[1]
        else:
            candidate = parse_qs(parts.query).get("v", [""])[0]
    else:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        raise ValueError("Invalid YouTube video URL")
    return candidate


class YouTubeFetcher:
    def __init__(self, fallback: Fetcher, robots: RobotsChecker) -> None:
        self.fallback = fallback
        self.robots = robots

    async def fetch(self, url: str) -> FetchResult:
        vid = video_id(url)
        if vid is None:
            return await self.fallback.fetch(url)
        await self.robots.check(url)
        try:
            transcript = await asyncio.to_thread(
                YouTubeTranscriptApi().fetch, vid, languages=["ru", "en"]
            )
        except YouTubeTranscriptApiException as exc:
            raise FetchError(f"YouTube transcript unavailable: {exc}", url=url) from exc
        paragraphs = "".join(f"<p>{html.escape(snippet.text)}</p>" for snippet in transcript)
        if not paragraphs:
            raise FetchError("YouTube transcript is empty", url=url)
        return FetchResult(
            url=url,
            status_code=200,
            content=(
                f"<html><head><title>YouTube {vid}</title></head>"
                f"<body><article>{paragraphs}</article></body></html>"
            ),
        )

    async def aclose(self) -> None:
        close = getattr(self.fallback, "aclose", None)
        if close is not None:
            await close()
