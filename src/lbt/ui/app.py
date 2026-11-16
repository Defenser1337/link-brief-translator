"""Streamlit demo UI.

A deliberately thin client: it only talks to the FastAPI service over HTTP, so
all business logic stays in one place (the API). Start the API first:

    lbt serve                 # http://127.0.0.1:8000
    streamlit run src/lbt/ui/app.py

Environment variables: ``LBT_API_URL`` (default ``http://127.0.0.1:8000``) and
``LBT_API_TIMEOUT`` (seconds, default 600 — local CPU models are slow).
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT = 600.0
LANGUAGES = {
    "English": "en",
    "Russian": "ru",
    "German": "de",
    "French": "fr",
    "Spanish": "es",
    "Italian": "it",
    "Portuguese": "pt",
    "Polish": "pl",
    "Ukrainian": "uk",
    "Turkish": "tr",
    "Chinese": "zh",
    "Japanese": "ja",
}
STRATEGIES = ["auto", "single-shot", "map-reduce", "refine"]


def api_url() -> str:
    return os.environ.get("LBT_API_URL", DEFAULT_API_URL).rstrip("/")


def api_timeout() -> float:
    try:
        return float(os.environ.get("LBT_API_TIMEOUT", DEFAULT_TIMEOUT))
    except ValueError:
        return DEFAULT_TIMEOUT


def summarize_payload(
    url: str,
    *,
    language: str,
    strategy: str,
    max_bullets: int,
    target_language: str | None,
    translate_full_text: bool,
    focus: str | None,
    use_cache: bool,
) -> dict[str, Any]:
    """Build the ``POST /summarize`` body."""
    return {
        "url": url,
        "language": language,
        "strategy": strategy,
        "max_bullets": max_bullets,
        "target_language": target_language or None,
        "translate_full_text": bool(translate_full_text and target_language),
        "focus": focus or None,
        "use_cache": use_cache,
    }


def fetch_health(base_url: str, timeout: float = 5.0) -> dict[str, Any] | None:
    """Return ``GET /health`` or ``None`` when the API is unreachable."""
    try:
        response = httpx.get(f"{base_url}/health", timeout=timeout)
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        return data
    except httpx.HTTPError:
        return None


def summarize(base_url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Call ``POST /summarize`` and return the JSON result."""
    response = httpx.post(f"{base_url}/summarize", json=payload, timeout=timeout)
    response.raise_for_status()
    data: dict[str, Any] = response.json()
    return data


def _render_summary(summary: dict[str, Any]) -> None:
    if summary.get("title"):
        st.subheader(summary["title"])
    if summary.get("tldr"):
        st.write(summary["tldr"])
    bullets = summary.get("bullets") or []
    if bullets:
        st.markdown("\n".join(f"- {bullet}" for bullet in bullets))


def _render_metrics(result: dict[str, Any]) -> None:
    usage = result.get("usage", {})
    columns = st.columns(4)
    columns[0].metric("Strategy", result.get("strategy", "?"))
    columns[1].metric("Chunks", result.get("chunks", 0))
    columns[2].metric("Tokens", usage.get("total_tokens", 0))
    columns[3].metric("Time", f"{result.get('elapsed_ms', 0) / 1000:.1f}s")
    if result.get("summary_cached"):
        st.caption("served from cache")


def _show_error(exc: httpx.HTTPError) -> None:
    detail: Any = str(exc)
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            payload = exc.response.json()
            detail = payload.get("detail", detail)
        except ValueError:
            detail = exc.response.text or detail
    st.error(f"Request failed: {detail}")


def main() -> None:
    st.set_page_config(page_title="link-brief-translator", page_icon="📰", layout="wide")
    st.title("link-brief-translator")
    st.caption("Paste a link, get a structured summary and its translation.")

    with st.sidebar:
        base_url = st.text_input("API URL", value=api_url())
        health = fetch_health(base_url)
        if health:
            st.success(f"API ok · model `{health.get('model')}`")
        else:
            st.warning("API is not reachable")

        language_name = st.selectbox("Summary language", list(LANGUAGES), index=0)
        target_name = st.selectbox("Translate to", ["(no translation)", *LANGUAGES], index=0)
        strategy = st.selectbox("Strategy", STRATEGIES, index=0)
        max_bullets = st.slider("Max bullets", min_value=1, max_value=20, value=7)
        focus = st.text_input("Focus (optional)", placeholder="e.g. pricing, methodology")
        full_text = st.checkbox("Translate the full article too", value=False)
        use_cache = st.checkbox("Use cache", value=True)
        with st.expander("RSS subscriptions"):
            rss_url = st.text_input("Feed URL", key="rss_url")
            if st.button("Add feed") and rss_url.strip():
                try:
                    response = httpx.post(
                        f"{base_url}/rss", json={"url": rss_url.strip()}, timeout=10
                    )
                    response.raise_for_status()
                except httpx.HTTPError as exc:
                    _show_error(exc)
            try:
                response = httpx.get(f"{base_url}/rss", timeout=10)
                response.raise_for_status()
                rss = response.json()
                for feed in rss["feeds"]:
                    st.caption(feed)
                    if st.button("Remove", key=f"remove-{feed}"):
                        response = httpx.request(
                            "DELETE", f"{base_url}/rss", json={"url": feed}, timeout=10
                        )
                        response.raise_for_status()
                        st.rerun()
                if st.button("Create digest now"):
                    response = httpx.post(f"{base_url}/rss/digest", timeout=api_timeout())
                    response.raise_for_status()
                    digest = response.json().get("job")
                    if digest:
                        st.session_state["selected_job"] = digest["id"]
                        st.success("Digest started")
                    else:
                        st.info("No new feed entries")
            except httpx.HTTPError as exc:
                _show_error(exc)

    length = st.selectbox("Summary length", ["short", "medium", "long"], index=1)
    urls = st.text_area(
        "Article URLs (one per line)",
        placeholder="https://en.wikipedia.org/wiki/Information_retrieval",
    )
    if st.button("Summarize", type="primary"):
        items = [line.strip() for line in urls.splitlines() if line.strip()]
        if not items:
            st.warning("Enter at least one URL")
        else:
            target_language = None if target_name == "(no translation)" else LANGUAGES[target_name]
            payload = summarize_payload(
                items[0],
                language=LANGUAGES[language_name],
                strategy=strategy,
                max_bullets=max_bullets,
                target_language=target_language,
                translate_full_text=full_text,
                focus=focus,
                use_cache=use_cache,
            )
            payload.pop("url")
            payload.update(urls=items, length=length)
            try:
                response = httpx.post(f"{base_url}/jobs", json=payload, timeout=api_timeout())
                response.raise_for_status()
                st.session_state["selected_job"] = response.json()["id"]
            except httpx.HTTPError as exc:
                _show_error(exc)

    @st.fragment(run_every=2)
    def jobs_panel() -> None:
        try:
            response = httpx.get(f"{base_url}/jobs", timeout=10)
            response.raise_for_status()
            jobs = response.json()
        except httpx.HTTPError as exc:
            _show_error(exc)
            return
        if not jobs:
            return
        ids = [job["id"] for job in jobs]
        selected = st.session_state.get("selected_job")
        index = ids.index(selected) if selected in ids else 0
        selected = st.selectbox(
            "Job history",
            ids,
            index=index,
            format_func=lambda value: (
                f"{value[:8]} · " + next(j["status"] for j in jobs if j["id"] == value)
            ),
        )
        st.session_state["selected_job"] = selected
        job = next(j for j in jobs if j["id"] == selected)
        st.caption(f"Status: {job['status']} · created {job['created_at']}")
        for item in job["items"]:
            with st.expander(f"{item['status']} · {item['url']}", expanded=True):
                total = item["chunks_total"]
                done = item["chunks_completed"]
                st.caption(f"{item['stage']} · chunks {done}/{total}")
                if total:
                    st.progress(min(done / total, 1.0))
                if item["error"]:
                    st.error(item["error"])
                result = item["result"]
                if result:
                    _render_metrics(result)
                    _render_summary(result["summary"])
                    if result.get("translated_summary"):
                        st.markdown("**Translation**")
                        _render_summary(result["translated_summary"])
                    if result.get("translated_text"):
                        st.markdown("**Full text translation**")
                        st.write(result["translated_text"])
        if job["status"] in ("completed", "failed"):
            for fmt in ("md", "json"):
                response = httpx.get(
                    f"{base_url}/jobs/{selected}/export", params={"format": fmt}, timeout=10
                )
                if response.is_success:
                    st.download_button(
                        f"Download {fmt.upper()}",
                        response.content,
                        file_name=f"job-{selected}.{fmt}",
                        mime="application/json" if fmt == "json" else "text/markdown",
                        key=f"download-{fmt}-{selected}",
                    )

    jobs_panel()


if __name__ == "__main__":  # pragma: no cover - Streamlit entry point
    main()
