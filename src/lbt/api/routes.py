"""HTTP routes."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response

from lbt import __version__
from lbt.api.schemas import (
    ArticleOut,
    CacheEntryOut,
    CacheStatsOut,
    HealthOut,
    JobIn,
    RSSIn,
    SummarizeIn,
    SummarizeOut,
    TranslateIn,
    TranslateOut,
    UsageOut,
)
from lbt.jobs import JobManager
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


@router.post("/jobs", status_code=202, tags=["jobs"])
async def create_job(payload: JobIn, request: Request) -> dict[str, Any]:
    values = payload.model_dump()
    urls = values.pop("urls")
    return cast(JobManager, request.app.state.jobs).create(urls, values)


@router.get("/jobs", tags=["jobs"])
async def list_jobs(request: Request) -> list[dict[str, Any]]:
    return cast(JobManager, request.app.state.jobs).list_jobs()


@router.get("/jobs/{job_id}", tags=["jobs"])
async def get_job(job_id: str, request: Request) -> dict[str, Any]:
    job = cast(JobManager, request.app.state.jobs).get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job


@router.get("/jobs/{job_id}/export", tags=["jobs"])
async def export_job(
    job_id: str, request: Request, format: Literal["md", "json"] = "md"
) -> Response:
    job = await get_job(job_id, request)
    if job["status"] in ("queued", "running"):
        raise HTTPException(409, "Job is still running")
    if format == "json":
        body = json.dumps(job, ensure_ascii=False, indent=2)
        media = "application/json"
    else:
        lines = [f"# Job {job_id}", ""]
        for item in job["items"]:
            lines.extend([f"## {item['url']}", ""])
            if item["error"]:
                lines.extend([f"Error: {item['error']}", ""])
            if item["result"]:
                result = item["result"]
                for label, summary in (
                    ("Summary", result["summary"]),
                    ("Translation", result.get("translated_summary")),
                ):
                    if summary:
                        lines.extend(
                            [
                                f"### {label}: {summary['title']}",
                                "",
                                summary["tldr"],
                                "",
                                *[f"- {b}" for b in summary["bullets"]],
                                "",
                            ]
                        )
                if result.get("translated_text"):
                    lines.extend(["### Full translation", "", result["translated_text"], ""])
        body = "\n".join(lines)
        media = "text/markdown"
    return Response(
        content=body,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="job-{job_id}.{format}"'},
    )


@router.get("/rss", tags=["rss"])
async def rss_list(request: Request) -> dict[str, Any]:
    return {"feeds": request.app.state.rss.feeds(), "digests": request.app.state.rss.digests()}


@router.post("/rss", tags=["rss"], status_code=201)
async def rss_add(payload: RSSIn, request: Request) -> dict[str, str]:
    return {"url": request.app.state.rss.add(payload.url)}


@router.delete("/rss", tags=["rss"], status_code=204)
async def rss_delete(payload: RSSIn, request: Request) -> Response:
    request.app.state.rss.remove(payload.url)
    return Response(status_code=204)


@router.post("/rss/digest", tags=["rss"])
async def rss_digest(request: Request) -> dict[str, Any]:
    job = await request.app.state.rss.run_digest()
    return {"job": job}
