from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from lbt.fetch.youtube import YouTubeFetcher, video_id
from lbt.llm.client import Completion, Usage
from lbt.llm.output import parse_summary
from lbt.pipeline import limit_summary
from lbt.translate import Translator


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://youtu.be/abcdefghijk", "abcdefghijk"),
        ("https://www.youtube.com/watch?v=abcdefghijk", "abcdefghijk"),
        ("https://example.org/a", None),
    ],
)
def test_youtube_video_id(url, expected):
    assert video_id(url) == expected


async def test_youtube_transcript_is_converted_to_article(monkeypatch):
    class API:
        def fetch(self, video, languages):
            return [SimpleNamespace(text="Safe <text>")]

    class Robots:
        async def check(self, url):
            return None

    monkeypatch.setattr("lbt.fetch.youtube.YouTubeTranscriptApi", API)
    fetcher = YouTubeFetcher(None, Robots())  # type: ignore[arg-type]
    result = await fetcher.fetch("https://youtu.be/abcdefghijk")
    assert "Safe &lt;text&gt;" in result.content


def test_summary_word_limit_updates_raw():
    result = limit_summary(
        parse_summary('{"title":"A","tldr":"one two three","bullets":["four five"]}'), 4
    )
    assert len(result.as_text().split()) <= 5  # markdown title prefix
    assert json.loads(result.raw)["bullets"] == []


async def test_document_translation_reports_chunks():
    class LLM:
        async def complete(self, messages, **kwargs):
            return Completion(text=messages[-1].content, model="fake", usage=Usage())

    progress = []
    result, _ = await Translator(LLM()).translate_document(
        "Alpha beta. " * 80,
        target_language="ru",
        chunk_tokens=30,
        progress=lambda *args: progress.append(args),
    )  # type: ignore[arg-type]
    assert len(progress) > 2
    assert progress[-1][1] == progress[-1][2]
    assert result.count("Alpha beta.") == 80
