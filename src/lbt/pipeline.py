"""End-to-end pipeline: fetch -> extract -> clean -> chunk -> summarize -> translate."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Literal

from lbt.cache import Cache, content_hash, make_key
from lbt.chunk.chunker import estimate_tokens
from lbt.clean.cleaner import TextCleaner
from lbt.config import Settings, get_settings
from lbt.errors import ExtractionError
from lbt.fetch import Fetcher, build_fetcher, extract_article
from lbt.llm.client import LLMClient, Usage
from lbt.llm.output import Summary, parse_summary
from lbt.logging import get_logger
from lbt.strategies import AUTO, create_strategy, select_strategy_name
from lbt.strategies.base import SummarizeOptions
from lbt.translate import TranslationResult, Translator
from lbt.urls import normalize_url

logger = get_logger(__name__)

#: Bump when prompts, output parsing, extraction or cleaning change, so old
#: summaries and articles are not reused.
_CACHE_VERSION = "2"


@dataclass(frozen=True, slots=True)
class FetchedArticle:
    """An article after fetch, extraction and cleaning."""

    url: str
    final_url: str
    title: str
    text: str
    byline: str | None = None
    language: str | None = None
    excerpt: str | None = None
    from_cache: bool = False

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def token_estimate(self) -> int:
        return estimate_tokens(self.text)


@dataclass(frozen=True, slots=True)
class SummarizeRequest:
    """A user request."""

    url: str
    language: str = "en"
    strategy: str = AUTO
    max_bullets: int = 7
    focus: str | None = None
    target_language: str | None = None
    translate_full_text: bool = False
    use_cache: bool = True
    length: Literal["short", "medium", "long"] = "medium"
    progress: Callable[[str, int, int], None] | None = None


@dataclass(frozen=True, slots=True)
class SummarizeResult:
    """Everything produced for one request."""

    url: str
    final_url: str
    title: str
    language: str
    strategy: str
    summary: Summary
    chunks: int
    usage: Usage
    elapsed_ms: float
    target_language: str | None = None
    translated_summary: Summary | None = None
    translated_text: str | None = None
    article_from_cache: bool = False
    summary_from_cache: bool = False
    translation_from_cache: bool = False

    @property
    def from_cache(self) -> bool:
        return self.summary_from_cache


class Pipeline:
    """Wires the fetch, cleaning, summarization and translation stages together."""

    def __init__(
        self,
        *,
        fetcher: Fetcher,
        llm: LLMClient,
        cache: Cache | None = None,
        cleaner: TextCleaner | None = None,
        translator: Translator | None = None,
        cache_profile: str = "",
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._fetcher = fetcher
        self._llm = llm
        self._cache = cache
        self._cleaner = cleaner or TextCleaner()
        self._translator = translator or Translator(llm)
        self._cache_profile = cache_profile
        self._clock = clock

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> Pipeline:
        """Build a pipeline using the environment configuration."""
        settings = settings or get_settings()
        return cls(
            fetcher=build_fetcher(settings),
            llm=LLMClient.from_settings(settings),
            cache=Cache.from_settings(settings),
            cache_profile=settings.cache_profile or f"{settings.llm_model}@{settings.llm_base_url}",
        )

    @property
    def cache(self) -> Cache | None:
        return self._cache

    @property
    def llm(self) -> LLMClient:
        return self._llm

    @property
    def translator(self) -> Translator:
        return self._translator

    async def translate_text(self, text: str, *, target_language: str) -> TranslationResult:
        """Translate free text (used by the API's /translate endpoint)."""
        translated, usage = await self._translator.translate_document(
            text, target_language=target_language
        )
        return TranslationResult(translated, target_language, usage)

    async def aclose(self) -> None:
        """Release network connections and the cache."""
        close_fetcher = getattr(self._fetcher, "aclose", None)
        if close_fetcher is not None:
            await close_fetcher()
        await self._llm.aclose()
        if self._cache is not None:
            await self._cache.aclose()

    async def __aenter__(self) -> Pipeline:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    # --- article ---------------------------------------------------------
    async def get_article(self, url: str, *, use_cache: bool = True) -> FetchedArticle:
        """Fetch, extract and clean an article (cached by URL)."""
        normalized = normalize_url(url)
        key = make_key("article", _CACHE_VERSION, normalized)

        if self._cache is not None and use_cache:
            cached = await self._cache.get_json(key)
            if isinstance(cached, dict) and isinstance(cached.get("text"), str):
                logger.info("pipeline.article_cache_hit", url=normalized)
                return FetchedArticle(
                    url=str(cached.get("url") or normalized),
                    final_url=str(cached.get("final_url") or normalized),
                    title=str(cached.get("title") or ""),
                    text=str(cached["text"]),
                    byline=_optional_str(cached.get("byline")),
                    language=_optional_str(cached.get("language")),
                    excerpt=_optional_str(cached.get("excerpt")),
                    from_cache=True,
                )

        result = await self._fetcher.fetch(normalized)
        extracted = extract_article(result.content, result.url)
        cleaned = self._cleaner.clean(extracted.text)
        if not cleaned.text.strip():
            raise ExtractionError(f"Article text was empty after cleaning: {normalized}")

        article = FetchedArticle(
            url=normalized,
            final_url=result.url,
            title=extracted.title,
            text=cleaned.text,
            byline=extracted.byline,
            language=extracted.language,
            excerpt=extracted.excerpt,
        )
        if self._cache is not None and use_cache:
            await self._cache.set_json(key, _article_payload(article))
        logger.info(
            "pipeline.article_ready",
            url=normalized,
            final_url=result.url,
            chars=article.char_count,
            tokens=article.token_estimate,
            removed_lines=cleaned.stats.removed_lines,
        )
        return article

    # --- summarize -------------------------------------------------------
    async def summarize(self, request: SummarizeRequest) -> SummarizeResult:
        """Run the full pipeline for one request."""
        started = self._clock()
        normalized = normalize_url(request.url)
        if request.progress:
            request.progress("fetch", 0, 0)
        article = await self.get_article(normalized, use_cache=request.use_cache)
        strategy_name = select_strategy_name(article.text, requested=request.strategy)

        summary, chunks, usage, summary_cached = await self._summarize_article(
            article, strategy_name, request
        )

        translated_summary: Summary | None = None
        translated_text: str | None = None
        translation_cached = False
        if request.target_language:
            if request.progress:
                # The summary is translated as one document; report it as one
                # unit so the job's chunk counters never drop back to 0/0.
                request.progress("translate", 0, 1)
            (
                translated_summary,
                translation_usage,
                translation_cached,
            ) = await self._translate_summary(
                summary,
                request.target_language,
                use_cache=request.use_cache,
                max_bullets=request.max_bullets,
            )
            usage = usage + translation_usage
            if request.progress:
                request.progress("translate", 1, 1)

            if request.translate_full_text:
                translated_text, full_usage = await self._translate_full_text(
                    article.text,
                    request.target_language,
                    use_cache=request.use_cache,
                    progress=request.progress,
                )
                usage = usage + full_usage

        result = SummarizeResult(
            url=normalized,
            final_url=article.final_url,
            title=article.title,
            language=request.language,
            strategy=strategy_name,
            summary=summary,
            chunks=chunks,
            usage=usage,
            elapsed_ms=round((self._clock() - started) * 1000, 1),
            target_language=request.target_language,
            translated_summary=translated_summary,
            translated_text=translated_text,
            article_from_cache=article.from_cache,
            summary_from_cache=summary_cached,
            translation_from_cache=translation_cached,
        )
        logger.info(
            "pipeline.done",
            url=normalized,
            strategy=strategy_name,
            chunks=chunks,
            duration_ms=result.elapsed_ms,
            total_tokens=usage.total_tokens,
            article_cached=article.from_cache,
            summary_cached=summary_cached,
            translation_cached=translation_cached,
        )
        return result

    # --- internals -------------------------------------------------------
    def _summary_key(
        self, article: FetchedArticle, strategy: str, request: SummarizeRequest
    ) -> str:
        return make_key(
            "summary",
            _CACHE_VERSION,
            self._cache_profile,
            content_hash(article.text),
            request.language,
            strategy,
            str(request.max_bullets),
            request.length,
            request.focus or "",
        )

    async def _summarize_article(
        self, article: FetchedArticle, strategy_name: str, request: SummarizeRequest
    ) -> tuple[Summary, int, Usage, bool]:
        key = self._summary_key(article, strategy_name, request)
        if self._cache is not None and request.use_cache:
            cached = await self._cache.get_json(key)
            if isinstance(cached, dict) and isinstance(cached.get("raw"), str):
                logger.info("pipeline.summary_cache_hit", url=article.url, strategy=strategy_name)
                return (
                    parse_summary(cached["raw"], max_bullets=request.max_bullets),
                    int(cached.get("chunks", 1)),
                    Usage(),
                    True,
                )

        strategy = create_strategy(strategy_name, self._llm)
        result = await strategy.summarize(
            article.text,
            SummarizeOptions(
                language=request.language,
                max_bullets=request.max_bullets,
                focus=" ".join(
                    filter(
                        None,
                        [
                            request.focus,
                            f"Keep the summary under {length_words(request.length)} words.",
                        ],
                    )
                ),
                max_output_tokens={"short": 256, "medium": 512, "long": 768}[request.length],
                progress=request.progress,
            ),
        )
        result = replace(
            result, summary=limit_summary(result.summary, length_words(request.length))
        )
        if self._cache is not None and request.use_cache:
            await self._cache.set_json(
                key,
                {
                    "raw": result.summary.raw,
                    "chunks": result.chunks,
                    "strategy": result.strategy,
                    "usage": asdict(result.usage),
                },
            )
        return result.summary, result.chunks, result.usage, False

    async def _translate_summary(
        self,
        summary: Summary,
        target_language: str,
        *,
        use_cache: bool,
        max_bullets: int | None = None,
    ) -> tuple[Summary, Usage, bool]:
        key = make_key(
            "translation",
            _CACHE_VERSION,
            self._cache_profile,
            content_hash(summary.raw),
            target_language,
        )
        if self._cache is not None and use_cache:
            cached = await self._cache.get_json(key)
            if isinstance(cached, dict) and isinstance(cached.get("raw"), str):
                logger.info("pipeline.translation_cache_hit", target_language=target_language)
                return parse_summary(cached["raw"], max_bullets=max_bullets), Usage(), True

        translated, usage = await self._translator.translate_summary(
            summary, target_language=target_language, max_bullets=max_bullets
        )
        if self._cache is not None and use_cache:
            await self._cache.set_json(key, {"raw": translated.raw})
        return translated, usage, False

    async def _translate_full_text(
        self,
        text: str,
        target_language: str,
        *,
        use_cache: bool,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> tuple[str, Usage]:
        key = make_key(
            "translation_full",
            _CACHE_VERSION,
            self._cache_profile,
            content_hash(text),
            target_language,
        )
        if self._cache is not None and use_cache:
            cached = await self._cache.get_json(key)
            if isinstance(cached, dict) and isinstance(cached.get("text"), str):
                return str(cached["text"]), Usage()

        translated, usage = await self._translator.translate_document(
            text, target_language=target_language, progress=progress
        )
        if self._cache is not None and use_cache:
            await self._cache.set_json(key, {"text": translated})
        return translated, usage


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _article_payload(article: FetchedArticle) -> dict[str, str | None]:
    return {
        "url": article.url,
        "final_url": article.final_url,
        "title": article.title,
        "text": article.text,
        "byline": article.byline,
        "language": article.language,
        "excerpt": article.excerpt,
    }


def length_words(length: str) -> int:
    return {"short": 80, "medium": 160, "long": 300}[length]


def limit_summary(summary: Summary, maximum: int) -> Summary:
    """Apply a hard word limit even when a model ignores the prompt."""
    remaining = maximum

    def take(value: str) -> str:
        nonlocal remaining
        words = value.split()
        result = " ".join(words[:remaining])
        remaining = max(0, remaining - len(words))
        return result

    title = take(summary.title)
    tldr = take(summary.tldr)
    bullets_list: list[str] = []
    for bullet in summary.bullets:
        if len(bullet.split()) > remaining:
            break
        bullets_list.append(take(bullet))
    bullets = tuple(bullets_list)
    raw = json.dumps({"title": title, "tldr": tldr, "bullets": bullets}, ensure_ascii=False)
    return Summary(title, tldr, bullets, raw)
