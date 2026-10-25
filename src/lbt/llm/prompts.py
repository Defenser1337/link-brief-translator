"""Prompt templates for summarization, reduction, refinement and translation.

All prompts are plain strings assembled here so they can be unit-tested and
tuned in one place. The final summary is always requested as a small JSON object
(``title`` / ``tldr`` / ``bullets``); intermediate ``map`` notes stay plain text
because that is much more reliable with small local models.
"""

from __future__ import annotations

from collections.abc import Sequence

from lbt.llm.client import ChatMessage

_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "ru": "Russian",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "pl": "Polish",
    "uk": "Ukrainian",
    "tr": "Turkish",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic",
    "hi": "Hindi",
}

_JSON_SHAPE = (
    '{"title": "a short title", "tldr": "a 2-3 sentence summary", '
    '"bullets": ["key point 1", "key point 2"]}'
)


def language_name(code: str | None) -> str:
    """Map an ISO code (``ru``) or name (``Russian``) to a display name."""
    if not code:
        return "English"
    return _LANGUAGE_NAMES.get(code.strip().lower(), code.strip())


def _summary_system(language: str, *, max_bullets: int) -> str:
    return (
        f"You are a careful, factual editor. You summarize articles in {language}.\n"
        "Rules:\n"
        "- Use only facts stated in the article; never invent details.\n"
        f"- Write everything in {language}, even if the article is in another language.\n"
        "- Be concise and specific; keep names, numbers and dates.\n"
        f"- Return at most {max_bullets} bullets, ordered by importance.\n"
        "- Respond with a single JSON object and nothing else, in exactly this shape:\n"
        f"{_JSON_SHAPE}\n"
        "Do not wrap the JSON in markdown fences and do not add commentary."
    )


def summarize_messages(
    text: str, *, language: str | None = "en", max_bullets: int = 7, focus: str | None = None
) -> list[ChatMessage]:
    """Single-shot summary of a whole article."""
    lang = language_name(language)
    instruction = f"Summarize the following article in {lang}.\n\n<article>\n{text}\n</article>"
    if focus:
        instruction += f"\n\nPay special attention to: {focus}."
    return [
        ChatMessage.system(_summary_system(lang, max_bullets=max_bullets)),
        ChatMessage.user(instruction),
    ]


def map_messages(
    chunk: str, *, language: str | None = "en", part: int | None = None, total: int | None = None
) -> list[ChatMessage]:
    """Extract key facts from one chunk (map phase)."""
    lang = language_name(language)
    where = f" (part {part} of {total})" if part is not None and total is not None else ""
    system = (
        f"You extract key facts from article fragments. Write in {lang}.\n"
        "Use only information present in the fragment. Do not add opinions or filler.\n"
        "Answer with 2-5 short bullet points, one fact per line, starting each line with '- '."
    )
    user = f"Key facts from fragment{where}:\n\n<fragment>\n{chunk}\n</fragment>"
    return [ChatMessage.system(system), ChatMessage.user(user)]


def merge_notes_messages(
    partials: Sequence[str], *, language: str | None = "en"
) -> list[ChatMessage]:
    """Merge several note sets into one (intermediate reduce level)."""
    lang = language_name(language)
    notes = "\n\n".join(
        f"<notes part={index}>\n{note}\n</notes>" for index, note in enumerate(partials, start=1)
    )
    system = (
        f"You merge notes extracted from one article. Write in {lang}.\n"
        "Keep only facts present in the notes; remove duplicates and trivia.\n"
        "Answer with 3-6 short bullet points, one fact per line, starting each line with '- '."
    )
    return [ChatMessage.system(system), ChatMessage.user(f"Merge these notes:\n\n{notes}")]


def reduce_messages(
    partials: Sequence[str],
    *,
    language: str | None = "en",
    max_bullets: int = 7,
) -> list[ChatMessage]:
    """Merge map-phase notes into the final JSON summary (reduce phase)."""
    lang = language_name(language)
    notes = "\n\n".join(
        f"<notes part={index}>\n{note}\n</notes>" for index, note in enumerate(partials, start=1)
    )
    user = (
        f"Below are key-fact notes extracted from consecutive parts of one article. "
        f"Merge them into a single coherent summary in {lang}, removing duplicates.\n\n{notes}"
    )
    return [
        ChatMessage.system(_summary_system(lang, max_bullets=max_bullets)),
        ChatMessage.user(user),
    ]


def refine_messages(
    current_summary: str,
    chunk: str,
    *,
    language: str | None = "en",
    max_bullets: int = 7,
) -> list[ChatMessage]:
    """Update the rolling summary with the next chunk (refine phase)."""
    lang = language_name(language)
    user = (
        f"Here is the current summary in {lang}:\n<current_summary>\n{current_summary}\n"
        f"</current_summary>\n\n"
        f"Here is the next part of the article:\n<next_part>\n{chunk}\n</next_part>\n\n"
        "Update the summary with any new, important facts from the next part. Keep it "
        "self-contained and remove information that turned out to be secondary. "
        "Return the full updated summary as JSON."
    )
    return [
        ChatMessage.system(_summary_system(lang, max_bullets=max_bullets)),
        ChatMessage.user(user),
    ]


def translate_messages(text: str, *, target_language: str) -> list[ChatMessage]:
    """Translate a piece of text, preserving its structure."""
    lang = language_name(target_language)
    system = (
        f"You are a professional translator. Translate the user's text into {lang}.\n"
        "Rules:\n"
        "- Translate faithfully; do not summarize, explain or add anything.\n"
        "- Preserve the structure (paragraphs, bullet points, JSON keys and values).\n"
        "- If the text is already in the target language, return it unchanged.\n"
        "- Output only the translation."
    )
    user = f"<text>\n{text}\n</text>"
    return [ChatMessage.system(system), ChatMessage.user(user)]
