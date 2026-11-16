"""Command line interface (typer).

Commands are thin wrappers over the same pipeline the API uses:

    lbt summarize <url> --lang ru --strategy map-reduce
    lbt translate "Hello world" --to de
    lbt article <url>
    lbt cache stats | clear
    lbt serve
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Coroutine
from dataclasses import asdict
from typing import Annotated, Any, TypeVar

import typer

from lbt import __version__
from lbt.cache import Cache, CacheStats
from lbt.config import get_settings
from lbt.errors import LbtError
from lbt.logging import configure_logging
from lbt.pipeline import FetchedArticle, Pipeline, SummarizeRequest, SummarizeResult

app = typer.Typer(
    help="Summarize and translate articles via URL.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
cache_app = typer.Typer(help="Inspect and clear the URL cache.", no_args_is_help=True)
app.add_typer(cache_app, name="cache")


@app.callback()
def _setup() -> None:
    """Configure logging to stderr so command output stays parseable."""
    configure_logging(get_settings(), stream=sys.stderr)


UrlArg = Annotated[str, typer.Argument(help="Article URL (http/https).")]
AsJson = Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")]


def _build_pipeline() -> Pipeline:
    """Create the pipeline (separated for tests)."""
    return Pipeline.from_settings(get_settings())


T = TypeVar("T")


def _run(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine from sync CLI code."""
    return asyncio.run(coro)


def _fail(exc: Exception) -> typer.Exit:
    typer.secho(f"error: {exc}", err=True, fg=typer.colors.RED)
    return typer.Exit(code=1)


def _summarize_result_payload(result: SummarizeResult) -> dict[str, Any]:
    return {
        "url": result.url,
        "final_url": result.final_url,
        "title": result.title,
        "language": result.language,
        "strategy": result.strategy,
        "summary": result.summary.to_dict(),
        "target_language": result.target_language,
        "translated_summary": (
            result.translated_summary.to_dict() if result.translated_summary else None
        ),
        "translated_text": result.translated_text,
        "chunks": result.chunks,
        "usage": asdict(result.usage),
        "elapsed_ms": result.elapsed_ms,
        "cached": {
            "article": result.article_from_cache,
            "summary": result.summary_from_cache,
            "translation": result.translation_from_cache,
        },
    }


def _render_summary(result: SummarizeResult) -> None:
    typer.secho(result.summary.title or result.title, bold=True)
    typer.echo(
        f"{result.url}  ({result.strategy}, {result.chunks} chunk(s), {result.elapsed_ms} ms)"
    )
    if result.from_cache:
        typer.secho("served from cache", dim=True)

    if result.summary.tldr:
        typer.echo()
        typer.echo(result.summary.tldr)
    if result.summary.bullets:
        typer.echo()
        for bullet in result.summary.bullets:
            typer.echo(f"  - {bullet}")

    if result.translated_summary is not None:
        translated = result.translated_summary
        typer.echo()
        typer.secho(
            f"--- translation ({result.target_language}) ---", bold=True, fg=typer.colors.CYAN
        )
        if translated.title:
            typer.secho(translated.title, bold=True)
        if translated.tldr:
            typer.echo()
            typer.echo(translated.tldr)
        if translated.bullets:
            typer.echo()
            for bullet in translated.bullets:
                typer.echo(f"  - {bullet}")

    if result.translated_text:
        typer.echo()
        typer.secho(
            f"--- full text translation ({result.target_language}) ---",
            bold=True,
            fg=typer.colors.CYAN,
        )
        typer.echo(result.translated_text)


async def _run_summarize(request: SummarizeRequest) -> SummarizeResult:
    pipeline = _build_pipeline()
    try:
        return await pipeline.summarize(request)
    finally:
        await pipeline.aclose()


async def _run_article(url: str, *, use_cache: bool) -> FetchedArticle:
    pipeline = _build_pipeline()
    try:
        return await pipeline.get_article(url, use_cache=use_cache)
    finally:
        await pipeline.aclose()


async def _run_translate(text: str, target_language: str) -> tuple[str, dict[str, Any]]:
    pipeline = _build_pipeline()
    try:
        result = await pipeline.translate_text(text, target_language=target_language)
        return result.text, asdict(result.usage)
    finally:
        await pipeline.aclose()


@app.command()
def summarize(
    url: UrlArg,
    lang: Annotated[str, typer.Option("--lang", help="Summary language code.")] = "en",
    translate_to: Annotated[
        str | None,
        typer.Option("--translate", "--to", help="Also translate the summary into this language."),
    ] = None,
    strategy: Annotated[
        str, typer.Option(help="auto | single-shot | map-reduce | refine")
    ] = "auto",
    max_bullets: Annotated[int, typer.Option(help="Maximum number of bullets.")] = 7,
    length: Annotated[str, typer.Option(help="short | medium | long")] = "medium",
    focus: Annotated[str | None, typer.Option(help="Optional aspect to emphasise.")] = None,
    full_text: Annotated[
        bool, typer.Option("--full-text", help="Also translate the whole article text.")
    ] = False,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Bypass the cache.")] = False,
    as_json: AsJson = False,
) -> None:
    """Fetch URL, summarize it and optionally translate the result."""
    if length not in ("short", "medium", "long"):
        raise typer.BadParameter("Choose short, medium or long", param_hint="--length")
    from typing import Literal, cast

    request = SummarizeRequest(
        url=url,
        length=cast(Literal["short", "medium", "long"], length),
        language=lang,
        strategy=strategy,
        max_bullets=max_bullets,
        focus=focus,
        target_language=translate_to,
        translate_full_text=full_text and translate_to is not None,
        use_cache=not no_cache,
    )
    try:
        result = _run(_run_summarize(request))
    except (LbtError, ValueError) as exc:
        raise _fail(exc) from exc

    if as_json:
        typer.echo(json.dumps(_summarize_result_payload(result), ensure_ascii=False, indent=2))
    else:
        _render_summary(result)


@app.command()
def article(
    url: UrlArg,
    as_json: AsJson = False,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Bypass the cache.")] = False,
) -> None:
    """Print the cleaned article text (useful for debugging extraction)."""
    try:
        fetched = _run(_run_article(url, use_cache=not no_cache))
    except (LbtError, ValueError) as exc:
        raise _fail(exc) from exc

    if as_json:
        payload = {
            "url": fetched.url,
            "final_url": fetched.final_url,
            "title": fetched.title,
            "byline": fetched.byline,
            "language": fetched.language,
            "char_count": fetched.char_count,
            "token_estimate": fetched.token_estimate,
            "text": fetched.text,
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        typer.secho(fetched.title or fetched.url, bold=True)
        typer.echo(fetched.text)


@app.command()
def translate(
    text: Annotated[str | None, typer.Argument(help="Text to translate (default: stdin).")] = None,
    to: Annotated[str, typer.Option("--to", help="Target language code.")] = "en",
    as_json: AsJson = False,
) -> None:
    """Translate text using the configured model."""
    if text is None:
        text = sys.stdin.read()
    if not text.strip():
        raise _fail(ValueError("No text to translate"))

    try:
        translated, usage = _run(_run_translate(text, to))
    except LbtError as exc:
        raise _fail(exc) from exc

    if as_json:
        typer.echo(json.dumps({"text": translated, "target_language": to, "usage": usage}))
    else:
        typer.echo(translated)


@cache_app.command("stats")
def cache_stats(as_json: AsJson = False) -> None:
    """Show cache size and hit/miss counters."""
    cache = Cache.from_settings(get_settings())
    try:
        stats = _run(_refresh_stats(cache))
    finally:
        _run(cache.aclose())

    if as_json:
        typer.echo(json.dumps(asdict(stats), indent=2))
    else:
        typer.echo(f"entries: {stats.entries}")
        typer.echo(f"hits:    {stats.hits}")
        typer.echo(f"misses:  {stats.misses}")
        typer.echo(f"hit rate: {stats.hit_rate:.0%}")
        typer.echo(f"path:    {cache.path}")


async def _refresh_stats(cache: Cache) -> CacheStats:
    return await cache.refresh_stats()


@cache_app.command("clear")
def cache_clear(
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
) -> None:
    """Delete every cached entry."""
    if not yes and not typer.confirm("Delete all cache entries?"):
        raise typer.Abort()

    cache = Cache.from_settings(get_settings())
    try:
        _run(cache.clear())
    finally:
        _run(cache.aclose())
    typer.echo("cache cleared")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Bind port.")] = 8000,
    reload: Annotated[bool, typer.Option(help="Reload on code changes (dev).")] = False,
) -> None:
    """Run the FastAPI service with uvicorn."""
    import uvicorn

    uvicorn.run("lbt.api.app:app", host=host, port=port, reload=reload)


@app.command()
def version() -> None:
    """Print version and the configured model endpoint."""
    settings = get_settings()
    typer.echo(f"lbt {__version__}")
    typer.echo(f"model: {settings.llm_model} at {settings.llm_base_url}")


if __name__ == "__main__":  # pragma: no cover
    app()
