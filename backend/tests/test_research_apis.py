"""Unit tests for external research API services, caching, retries, and endpoints."""

import json

from fastapi.testclient import TestClient
import httpx
import pytest

from app.main import app
from app.services.arxiv_service import ArxivService, get_arxiv_service
from app.services.crossref_service import CrossrefService, get_crossref_service
from app.services.research_http import (
    ResearchConfigError,
    ResearchRateLimitError,
    TTLCache,
)
from app.services.semantic_scholar_service import (
    SemanticScholarService,
    get_semantic_scholar_service,
)
from app.services.tavily_service import TavilyService, get_tavily_service

_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _patch_research_http(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    transport = httpx.MockTransport(handler)

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr("app.services.research_http.httpx.AsyncClient", factory)


@pytest.mark.anyio
async def test_tavily_requires_api_key():
    service = TavilyService(api_key="", cache=TTLCache())
    with pytest.raises(ResearchConfigError):
        await service.search(query="latest AI research")


@pytest.mark.anyio
async def test_tavily_normalizes_and_caches_results(monkeypatch: pytest.MonkeyPatch):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.headers["Authorization"] == "Bearer tvly-secret"
        body = json.loads(request.content)
        assert body["include_published_date"] is True
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "AI Overview",
                        "url": "https://example.org/ai-overview",
                        "content": "Concise overview snippet.",
                        "published_date": "Tue, 11 Mar 2025 17:00:00 GMT",
                        "score": 0.92,
                    },
                    {
                        "title": "No Date Page",
                        "url": "https://example.org/no-date",
                        "content": None,
                        "published_date": None,
                    },
                ]
            },
        )

    _patch_research_http(monkeypatch, handler)
    service = TavilyService(api_key="tvly-secret", cache=TTLCache(ttl_seconds=60))

    first = await service.search(query="AI research", max_results=2)
    second = await service.search(query="AI research", max_results=2)

    assert calls == 1
    assert first.cached is False
    assert second.cached is True
    assert first.total_results == 2
    assert first.sources[0].url == "https://example.org/ai-overview"
    assert first.sources[0].published_year == 2025
    assert first.sources[1].published_date is None
    assert first.sources[1].snippet is None


@pytest.mark.anyio
async def test_semantic_scholar_retries_and_raises_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
):
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.headers.get("x-api-key") == "s2-key"
        return httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limit")

    _patch_research_http(monkeypatch, handler)
    service = SemanticScholarService(
        api_key="s2-key",
        max_retries=1,
        cache=TTLCache(ttl_seconds=0),
    )

    with pytest.raises(ResearchRateLimitError):
        await service.search(query="transformers")
    assert attempts == 2


@pytest.mark.anyio
async def test_crossref_handles_missing_fields_and_404(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/works/10.9999/missing"):
            return httpx.Response(404, text="Resource not found")
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.1000/minimal",
                            "title": ["Minimal Record"],
                            "URL": "https://doi.org/10.1000/minimal",
                        }
                    ]
                }
            },
        )

    _patch_research_http(monkeypatch, handler)
    service = CrossrefService(mailto="dev@example.com", cache=TTLCache(ttl_seconds=60))

    not_found = await service.search(doi="10.9999/missing")
    assert not_found.total_results == 0
    assert not_found.sources == []

    keyword_res = await service.search(query="minimal", rows=1)
    assert keyword_res.total_results == 1
    source = keyword_res.sources[0]
    assert source.doi == "10.1000/minimal"
    assert source.authors == []
    assert source.published_date is None
    assert source.url == "https://doi.org/10.1000/minimal"


def test_independent_research_endpoints(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.tavily.com":
            return httpx.Response(
                200,
                json={"results": [{"title": "Web Hit", "url": "https://example.com"}]},
            )
        if host == "export.arxiv.org":
            return httpx.Response(
                200,
                text="""<?xml version="1.0"?>
                <feed xmlns="http://www.w3.org/2005/Atom">
                  <entry>
                    <id>http://arxiv.org/abs/2501.00001v1</id>
                    <title>arXiv Hit</title>
                  </entry>
                </feed>""",
            )
        if host == "api.semanticscholar.org":
            return httpx.Response(
                200,
                json={"data": [{"paperId": "s2-1", "title": "S2 Hit", "citationCount": 5}]},
            )
        if host == "api.crossref.org":
            return httpx.Response(
                200,
                json={"message": {"items": [{"DOI": "10.1/a", "title": ["CR Hit"]}]}},
            )
        return httpx.Response(404)

    _patch_research_http(monkeypatch, handler)
    no_cache = TTLCache(ttl_seconds=0)
    app.dependency_overrides[get_tavily_service] = lambda: TavilyService(
        api_key="test-key", cache=no_cache
    )
    app.dependency_overrides[get_arxiv_service] = lambda: ArxivService(cache=no_cache)
    app.dependency_overrides[get_semantic_scholar_service] = lambda: SemanticScholarService(
        cache=no_cache
    )
    app.dependency_overrides[get_crossref_service] = lambda: CrossrefService(cache=no_cache)

    try:
        client = TestClient(app)

        r1 = client.post("/api/research/tavily", json={"query": "test"})
        assert r1.status_code == 200
        assert r1.json()["sources"][0]["source_type"] == "web"

        r2 = client.post("/api/research/arxiv", json={"query": "test"})
        assert r2.status_code == 200
        assert r2.json()["sources"][0]["source_type"] == "arxiv"

        r3 = client.post("/api/research/semantic-scholar", json={"query": "test"})
        assert r3.status_code == 200
        assert r3.json()["sources"][0]["citation_count"] == 5

        r4 = client.post("/api/research/crossref", json={"query": "test"})
        assert r4.status_code == 200
        assert r4.json()["sources"][0]["doi"] == "10.1/a"
    finally:
        app.dependency_overrides.clear()
