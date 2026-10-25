"""HTTP routes."""

from __future__ import annotations

from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from lbt import __version__
from lbt.api.schemas import (
    ArticleOut,
    CacheEntryOut,
    CacheStatsOut,
    HealthOut,
    SummarizeIn,
    SummarizeOut,
    TranslateIn,
    TranslateOut,
    UsageOut,
)
from lbt.pipeline import Pipeline
from lbt.strategies import STRATEGY_NAMES

router = APIRouter()


def get_pipeline(request: Request) -> Pipeline:
    """FastAPI dependency returning the application-wide pipeline."""
    return cast(Pipeline, request.app.state.pipeline)


PipelineDep = Annotated[Pipeline, Depends(get_pipeline)]


@router.get("/health", response_model=HealthOut, tags=["meta"])
async def health(pipeline: PipelineDep) -> HealthOut:
    """Report service health and the configured model."""
    return HealthOut(
        version=__version__,
        model=pipeline.llm.model,
        base_url=pipeline.llm.base_url,
        strategies=list(STRATEGY_NAMES),
        cache_enabled=pipeline.cache is not None,
    )


@router.post("/summarize", response_model=SummarizeOut, tags=["pipeline"])
async def summarize(payload: SummarizeIn, pipeline: PipelineDep) -> SummarizeOut:
    """Fetch an article, summarize it and optionally translate the result."""
    result = await pipeline.summarize(payload.to_request())
    return SummarizeOut.from_result(result)


@router.get("/article", response_model=ArticleOut, tags=["pipeline"])
async def get_article(
    pipeline: PipelineDep,
    url: Annotated[str, Query(description="Article URL")],
    use_cache: bool = True,
) -> ArticleOut:
    """Return the cleaned article text without summarizing it."""
    article = await pipeline.get_article(url, use_cache=use_cache)
    return ArticleOut.from_article(article)


@router.post("/translate", response_model=TranslateOut, tags=["pipeline"])
async def translate(payload: TranslateIn, pipeline: PipelineDep) -> TranslateOut:
    """Translate arbitrary text into the target language."""
    result = await pipeline.translate_text(payload.text, target_language=payload.target_language)
    return TranslateOut(
        text=result.text,
        target_language=result.target_language,
        usage=UsageOut.from_usage(result.usage),
    )


@router.get("/cache/stats", response_model=CacheStatsOut, tags=["cache"])
async def cache_stats(pipeline: PipelineDep) -> CacheStatsOut:
    """Hit/miss counters and the number of cached entries."""
    cache = pipeline.cache
    if cache is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="Cache is disabled")
    stats = await cache.refresh_stats()
    return CacheStatsOut(
        entries=stats.entries, hits=stats.hits, misses=stats.misses, hit_rate=stats.hit_rate
    )


@router.get("/cache/{key}", response_model=CacheEntryOut, tags=["cache"])
async def cache_entry(key: str, pipeline: PipelineDep) -> CacheEntryOut:
    """Read a single cache entry by key."""
    cache = pipeline.cache
    if cache is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="Cache is disabled")
    entry = await cache.get(key)
    if entry is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Cache entry not found")
    return CacheEntryOut(
        key=entry.key,
        value=entry.value,
        created_at=entry.created_at,
        expires_at=entry.expires_at,
    )


@router.delete("/cache", status_code=status.HTTP_204_NO_CONTENT, tags=["cache"])
async def clear_cache(pipeline: PipelineDep) -> None:
    """Drop every cache entry."""
    cache = pipeline.cache
    if cache is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="Cache is disabled")
    await cache.clear()
