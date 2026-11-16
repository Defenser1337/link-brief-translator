"""Jobs persist, expose progress and isolate failures; RSS creates digest jobs."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from lbt.api.app import create_app
from lbt.config import Settings
from lbt.llm.client import Usage
from lbt.llm.output import parse_summary
from lbt.pipeline import SummarizeResult


class PipelineStub:
    def __init__(self) -> None:
        self.llm = SimpleNamespace(model="fake", base_url="http://fake")
        self.cache = None

    async def summarize(self, request):
        if request.progress:
            request.progress("summarize", 1, 2)
        if request.url.endswith("/fail"):
            raise ValueError("source failed")
        return SummarizeResult(
            url=request.url,
            final_url=request.url,
            title="Title",
            language=request.language,
            strategy="map-reduce",
            summary=parse_summary('{"title":"Title","tldr":"Result","bullets":["fact"]}'),
            chunks=2,
            usage=Usage(),
            elapsed_ms=1,
        )

    async def aclose(self):
        pass


def client_for(path: Path) -> TestClient:
    settings = Settings(_env_file=None, cache_dir=path, log_level="CRITICAL")
    return TestClient(create_app(settings=settings, pipeline_factory=PipelineStub))  # type: ignore[arg-type]


def wait_job(client: TestClient, job_id: str) -> dict:
    for _ in range(100):
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.01)
    raise AssertionError("Job did not finish")


def test_batch_jobs_export_and_history_persist(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        response = client.post(
            "/jobs",
            json={
                "urls": ["https://example.org/ok", "https://example.org/fail"],
                "length": "short",
            },
        )
        assert response.status_code == 202
        job_id = response.json()["id"]
        job = wait_job(client, job_id)
        assert job["status"] == "completed"
        assert job["items"][0]["result"]["summary"]["tldr"] == "Result"
        assert job["items"][0]["chunks_completed"] == 1
        assert job["items"][1]["error"] == "source failed"
        assert client.get(f"/jobs/{job_id}/export?format=md").text.find("Result") >= 0
        assert client.get(f"/jobs/{job_id}/export?format=json").json()["id"] == job_id
        assert client.get("/jobs/unknown").status_code == 404
        assert client.post("/jobs", json={"urls": []}).status_code == 422
    with client_for(tmp_path) as client:
        assert client.get(f"/jobs/{job_id}").json()["status"] == "completed"
        assert client.get("/jobs").json()[0]["id"] == job_id


def test_rss_digest_creates_a_job_and_deduplicates(tmp_path: Path, monkeypatch) -> None:
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url):
            return httpx.Response(
                200,
                content=b'<rss version="2.0"><channel><title>Feed</title><item><title>One</title><link>https://example.org/one</link></item></channel></rss>',
                request=httpx.Request("GET", url),
            )

    monkeypatch.setattr("lbt.rss.httpx.AsyncClient", lambda **kwargs: FakeClient())
    with client_for(tmp_path) as client:
        assert client.post("/rss", json={"url": "https://example.org/feed"}).status_code == 201
        assert client.get("/rss").json()["feeds"] == ["https://example.org/feed"]
        job = client.post("/rss/digest").json()["job"]
        assert wait_job(client, job["id"])["items"][0]["url"] == "https://example.org/one"
        assert client.post("/rss/digest").json()["job"] is None
        assert (
            client.request("DELETE", "/rss", json={"url": "https://example.org/feed"}).status_code
            == 204
        )
