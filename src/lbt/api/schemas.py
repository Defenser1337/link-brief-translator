"""Request/response models for the REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from lbt.llm.client import Usage
from lbt.llm.output import Summary
from lbt.pipeline import FetchedArticle, SummarizeRequest, SummarizeResult
from lbt.urls import normalize_url

StrategyName = Literal["auto", "single-shot", "map-reduce", "refine"]


class SummarizeIn(BaseModel):
    """Body of ``POST /summarize``."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(description="Article URL (http/https).")
    language: str = Field(
        default="en", min_length=2, max_length=16, description="Summary language."
    )
    strategy: StrategyName = "auto"
    length: Literal["short", "medium", "long"] = "medium"
    max_bullets: int = Field(default=7, ge=1, le=20)
    focus: str | None = Field(default=None, max_length=200)
    target_language: str | None = Field(
        default=None, min_length=2, max_length=16, description="Also translate the summary."
    )
    translate_full_text: bool = False
    use_cache: bool = True

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        return normalize_url(value)

    def to_request(self) -> SummarizeRequest:
        return SummarizeRequest(
            url=self.url,
            language=self.language,
            strategy=self.strategy,
            length=self.length,
            max_bullets=self.max_bullets,
            focus=self.focus,
            target_language=self.target_language,
            translate_full_text=self.translate_full_text,
            use_cache=self.use_cache,
        )


class SummaryOut(BaseModel):
    """Structured summary."""

    title: str
    tldr: str
    bullets: list[str]

    @classmethod
    def from_summary(cls, summary: Summary) -> SummaryOut:
        return cls(title=summary.title, tldr=summary.tldr, bullets=list(summary.bullets))


class UsageOut(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    calls: int

    @classmethod
    def from_usage(cls, usage: Usage) -> UsageOut:
        return cls(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            calls=usage.calls,
        )


class SummarizeOut(BaseModel):
    """Result of ``POST /summarize``."""

    url: str
    final_url: str
    title: str
    language: str
    strategy: str
    summary: SummaryOut
    target_language: str | None = None
    translated_summary: SummaryOut | None = None
    translated_text: str | None = None
    chunks: int
    usage: UsageOut
    elapsed_ms: float
    article_cached: bool
    summary_cached: bool
    translation_cached: bool

    @classmethod
    def from_result(cls, result: SummarizeResult) -> SummarizeOut:
        return cls(
            url=result.url,
            final_url=result.final_url,
            title=result.title,
            language=result.language,
            strategy=result.strategy,
            summary=SummaryOut.from_summary(result.summary),
            target_language=result.target_language,
            translated_summary=(
                SummaryOut.from_summary(result.translated_summary)
                if result.translated_summary is not None
                else None
            ),
            translated_text=result.translated_text,
            chunks=result.chunks,
            usage=UsageOut.from_usage(result.usage),
            elapsed_ms=result.elapsed_ms,
            article_cached=result.article_from_cache,
            summary_cached=result.summary_from_cache,
            translation_cached=result.translation_from_cache,
        )


class ArticleOut(BaseModel):
    """Result of ``GET /article``."""

    url: str
    final_url: str
    title: str
    text: str
    char_count: int
    token_estimate: int
    byline: str | None = None
    language: str | None = None
    from_cache: bool

    @classmethod
    def from_article(cls, article: FetchedArticle) -> ArticleOut:
        return cls(
            url=article.url,
            final_url=article.final_url,
            title=article.title,
            text=article.text,
            char_count=article.char_count,
            token_estimate=article.token_estimate,
            byline=article.byline,
            language=article.language,
            from_cache=article.from_cache,
        )


class TranslateIn(BaseModel):
    """Body of ``POST /translate``."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=20_000)
    target_language: str = Field(min_length=2, max_length=16)


class TranslateOut(BaseModel):
    text: str
    target_language: str
    usage: UsageOut


class HealthOut(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    model: str
    base_url: str
    strategies: list[str]
    cache_enabled: bool


class CacheEntryOut(BaseModel):
    key: str
    value: str
    created_at: float
    expires_at: float


class CacheStatsOut(BaseModel):
    entries: int
    hits: int
    misses: int
    hit_rate: float


class JobIn(BaseModel):
    """A batch of URLs with shared summarization options."""

    model_config = ConfigDict(extra="forbid")
    urls: list[str] = Field(min_length=1, max_length=50)
    language: str = Field(default="en", min_length=2, max_length=16)
    strategy: StrategyName = "auto"
    length: Literal["short", "medium", "long"] = "medium"
    max_bullets: int = Field(default=7, ge=1, le=20)
    focus: str | None = Field(default=None, max_length=200)
    target_language: str | None = Field(default=None, min_length=2, max_length=16)
    translate_full_text: bool = False
    use_cache: bool = True

    @field_validator("urls")
    @classmethod
    def validate_urls(cls, urls: list[str]) -> list[str]:
        return [normalize_url(url) for url in urls]


class RSSIn(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
