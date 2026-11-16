"""FastAPI application factory.

The pipeline is created once per process (in the lifespan) and shared by every
request; the API layer itself is thin and only maps domain errors to HTTP codes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.responses import Response

from lbt import __version__
from lbt.api.routes import router
from lbt.config import Settings, get_settings
from lbt.errors import (
    ExtractionError,
    FetchError,
    InvalidUrlError,
    LLMError,
    RobotsDisallowedError,
    StrategyError,
)
from lbt.logging import (
    bind_correlation_id,
    clear_correlation_id,
    configure_logging,
    new_correlation_id,
)
from lbt.pipeline import Pipeline

PipelineFactory = Callable[[], Pipeline]

_ERROR_STATUS: dict[type[Exception], int] = {
    InvalidUrlError: 400,
    RobotsDisallowedError: 403,
    FetchError: 502,
    ExtractionError: 422,
    StrategyError: 422,
    LLMError: 503,
}


def create_app(
    *,
    settings: Settings | None = None,
    pipeline_factory: PipelineFactory | None = None,
) -> FastAPI:
    """Build the ASGI application.

    ``pipeline_factory`` lets tests inject a pipeline with fake fetchers/models.
    """
    settings = settings or get_settings()
    factory: PipelineFactory = pipeline_factory or (lambda: Pipeline.from_settings(settings))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings)
        app.state.pipeline = factory()
        from lbt.jobs import JobManager

        app.state.jobs = JobManager(
            settings.cache_dir / "jobs.sqlite3", app.state.pipeline, settings.max_concurrency
        )
        from lbt.rss import RSSService

        app.state.rss = RSSService(app.state.jobs, settings.rss_hour, settings.rss_timezone)
        try:
            yield
        finally:
            app.state.rss.close()
            await app.state.jobs.close()
            await app.state.pipeline.aclose()

    app = FastAPI(
        title="link-brief-translator",
        version=__version__,
        summary="Summarize and translate articles via URL.",
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.middleware("http")
    async def correlation_id_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        cid = request.headers.get("x-request-id") or new_correlation_id()
        bind_correlation_id(cid)
        try:
            response = await call_next(request)
        finally:
            clear_correlation_id()
        response.headers["X-Request-ID"] = cid
        return response

    for error_type, status_code in _ERROR_STATUS.items():
        app.add_exception_handler(error_type, _make_error_handler(status_code))

    @app.exception_handler(ValueError)
    async def _value_error_handler(request: Request, exc: Exception) -> JSONResponse:
        return _error_response(400, exc)

    return app


def _error_response(status_code: int, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"detail": str(exc) or type(exc).__name__, "error": type(exc).__name__},
    )


def _make_error_handler(
    status_code: int,
) -> Callable[[Request, Exception], Awaitable[JSONResponse]]:
    async def handler(request: Request, exc: Exception) -> JSONResponse:
        return _error_response(status_code, exc)

    return handler


app = create_app()
