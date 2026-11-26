"""Unit tests for OpenAlex, PubMed, source validation, deduplication, and Tavily fallback."""

from fastapi.testclient import TestClient
import httpx
import pytest

from app.main import app
from app.schemas.research import ResearchSource
from app.services.arxiv_service import ArxivService
from app.services.crossref_service import CrossrefService
from app.services.deduplication_service import deduplicate_sources
from app.services.openalex_service import OpenAlexService, get_openalex_service
from app.services.pubmed_service import PubMedService, get_pubmed_service
from app.services.research_http import ResearchRateLimitError, TTLCache
from app.services.research_service import ResearchService
from app.services.source_validator import filter_valid_sources, validate_source
from app.services.tavily_service import TavilyService
from app.tools import OpenAlexTool, PubMedTool, ToolRegistry

_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _patch_http(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    transport = httpx.MockTransport(handler)

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr("app.services.research_http.httpx.AsyncClient", factory)


@pytest.mark.anyio
async def test_openalex_service_normalizes_abstract_institutions_and_pagination(
    monkeypatch: pytest.MonkeyPatch,
):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert "api.openalex.org/works" in str(request.url)
        assert request.url.params["page"] == "2"
        assert request.url.params["per-page"] == "3"
        assert request.url.params["api_key"] == "oa-free-key"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W123456",
                        "display_name": "Agentic AI Systems Survey",
                        "doi": "https://doi.org/10.1000/agentic.1",
                        "publication_date": "2025-03-10",
                        "publication_year": 2025,
                        "cited_by_count": 48,
                        "primary_location": {
                            "landing_page_url": "https://journal.example.org/agentic",
                            "pdf_url": "https://journal.example.org/agentic.pdf",
                            "source": {"display_name": "AI Journal"},
                        },
                        "authorships": [
                            {
                                "author": {"display_name": "Alice Smith"},
                                "institutions": [{"display_name": "MIT"}],
                            }
                        ],
                        "abstract_inverted_index": {
                            "Agentic": [0],
                            "AI": [1],
                            "survey": [2],
                        },
                    }
                ]
            },
        )

    _patch_http(monkeypatch, handler)
    service = OpenAlexService(
        api_key="oa-free-key",
        cache=TTLCache(ttl_seconds=60),
    )

    first = await service.search(query="Agentic AI", page=2, per_page=3)
    second = await service.search(query="Agentic AI", page=2, per_page=3)

    assert calls == 1
    assert first.cached is False
    assert second.cached is True
    src = first.sources[0]
    assert src.source_type == "openalex"
    assert src.title == "Agentic AI Systems Survey"
    assert src.url == "https://journal.example.org/agentic"
    assert src.doi == "10.1000/agentic.1"
    assert src.abstract == "Agentic AI survey"
    assert src.institutions == ["MIT"]
    assert src.citation_count == 48
    assert src.external_id == "W123456"


@pytest.mark.anyio
async def test_openalex_handles_429_rate_limit(monkeypatch: pytest.MonkeyPatch):
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limit")

    _patch_http(monkeypatch, handler)
    service = OpenAlexService(max_retries=1, cache=TTLCache(ttl_seconds=0))

    with pytest.raises(ResearchRateLimitError):
        await service.search(query="RAG")


@pytest.mark.anyio
async def test_pubmed_service_parses_esearch_and_efetch_xml(
    monkeypatch: pytest.MonkeyPatch,
):
    efetch_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID Version="1">41234567</PMID>
          <Article>
            <Journal>
              <JournalIssue>
                <PubDate><Year>2025</Year><Month>04</Month><Day>12</Day></PubDate>
              </JournalIssue>
              <Title>Journal of Oncology</Title>
            </Journal>
            <ArticleTitle>Targeted Immunotherapy in Solid Tumors</ArticleTitle>
            <Abstract>
              <AbstractText Label="BACKGROUND">Novel cancer treatment outcomes.</AbstractText>
            </Abstract>
            <AuthorList>
              <Author><LastName>Patel</LastName><ForeName>Ravi</ForeName></Author>
            </AuthorList>
          </Article>
        </MedlineCitation>
        <PubmedData>
          <ArticleIdList>
            <ArticleId IdType="doi">10.1001/oncology.2025</ArticleId>
          </ArticleIdList>
        </PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>"""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "esearch.fcgi" in url:
            return httpx.Response(200, json={"esearchresult": {"idlist": ["41234567"]}})
        if "efetch.fcgi" in url:
            return httpx.Response(200, text=efetch_xml)
        return httpx.Response(404)

    _patch_http(monkeypatch, handler)
    service = PubMedService(min_interval_seconds=0.0, cache=TTLCache(ttl_seconds=60))
    res = await service.search(query="cancer treatment", max_results=3)

    assert res.provider == "pubmed"
    assert res.total_results == 1
    src = res.sources[0]
    assert src.pmid == "41234567"
    assert src.external_id == "41234567"
    assert src.url == "https://pubmed.ncbi.nlm.nih.gov/41234567/"
    assert src.authors == ["Ravi Patel"]
    assert src.published_date == "2025-04-12"
    assert src.doi == "10.1001/oncology.2025"
    assert "BACKGROUND: Novel cancer treatment outcomes." in (src.abstract or "")


@pytest.mark.anyio
async def test_tavily_credit_exhaustion_circuit_breaker_stops_repeated_calls(
    monkeypatch: pytest.MonkeyPatch,
):
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(402, text="Credits exhausted")

    _patch_http(monkeypatch, handler)
    tavily = TavilyService(
        api_key="tvly-test",
        max_retries=0,
        cooldown_seconds=300,
        cache=TTLCache(ttl_seconds=0),
        circuit_state={},
    )

    first = await tavily.search(query="latest AI", allow_fallback=True)
    second = await tavily.search(query="another AI query", allow_fallback=True)

    assert calls == 1
    assert first.available is False
    assert second.available is False
    assert "unavailable" in (first.notice or "").lower()
    assert "skipped" in (second.notice or "").lower()


@pytest.mark.anyio
async def test_research_service_runs_only_selected_providers_and_falls_back_gracefully(
    monkeypatch: pytest.MonkeyPatch,
):
    called_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_hosts.append(request.url.host)
        if request.url.host == "api.tavily.com":
            return httpx.Response(429, text="Monthly credit limit exceeded")
        if request.url.host == "export.arxiv.org":
            return httpx.Response(
                200,
                text="""<?xml version="1.0"?>
                <feed xmlns="http://www.w3.org/2005/Atom">
                  <entry>
                    <id>http://arxiv.org/abs/2501.00001v1</id>
                    <title>Agentic AI Preprint</title>
                  </entry>
                </feed>""",
            )
        if request.url.host == "api.openalex.org":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W999",
                            "display_name": "Agentic AI Preprint",
                            "primary_location": {
                                "landing_page_url": "https://arxiv.org/abs/2501.00001v2"
                            },
                        }
                    ]
                },
            )
        return httpx.Response(404)

    _patch_http(monkeypatch, handler)
    no_cache = TTLCache(ttl_seconds=0)
    service = ResearchService(
        tavily=TavilyService(
            api_key="tvly-test",
            max_retries=0,
            cache=no_cache,
            circuit_state={},
        ),
        arxiv=ArxivService(min_interval_seconds=0.0, cache=no_cache),
        openalex=OpenAlexService(cache=no_cache),
        crossref=CrossrefService(cache=no_cache),
        pubmed=PubMedService(min_interval_seconds=0.0, cache=no_cache),
    )

    out = await service.search_providers(
        query="Latest developments in Agentic AI",
        providers=["tavily", "arxiv", "openalex"],
    )

    assert "api.crossref.org" not in called_hosts
    assert "eutils.ncbi.nlm.nih.gov" not in called_hosts
    assert out["total_results"] == 1
    assert out["duplicates_removed"] == 1
    assert any("tavily" in n.lower() or "web search" in n.lower() for n in out["notices"])


def test_deduplication_service_matches_doi_arxiv_id_and_url():
    s1 = ResearchSource(
        source_type="arxiv",
        title="Paper A",
        url="http://arxiv.org/abs/2401.12345v1",
        arxiv_id="2401.12345v1",
    )
    s2 = ResearchSource(
        source_type="openalex",
        title="Paper A",
        url="https://arxiv.org/abs/2401.12345v2",
        doi="10.1000/paper-a",
        citation_count=20,
    )
    s3 = ResearchSource(
        source_type="crossref",
        title="Paper A Published",
        url="https://doi.org/10.1000/paper-a",
        doi="10.1000/PAPER-A",
        journal="NeurIPS",
    )

    unique, removed = deduplicate_sources([s1, s2, s3])
    assert len(unique) == 1
    assert removed == 2
    assert unique[0].doi == "10.1000/paper-a"
    assert unique[0].citation_count == 20
    assert unique[0].journal == "NeurIPS"


def test_source_validator_rejects_missing_url_or_title():
    valid_src = ResearchSource(
        source_type="pubmed",
        title="Cancer Study",
        url="https://pubmed.ncbi.nlm.nih.gov/12345/",
        pmid="12345",
    )
    invalid_url = ResearchSource(
        source_type="web",
        title="Broken URL",
        url="not-a-valid-url",
    )
    empty_title = ResearchSource(
        source_type="web",
        title="   ",
        url="https://example.org",
    )

    assert validate_source(valid_src)[0] is True
    kept, rejected = filter_valid_sources([valid_src, invalid_url, empty_title])
    assert len(kept) == 1
    assert rejected == 2


@pytest.mark.anyio
async def test_openalex_and_pubmed_tools_and_endpoints(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.openalex.org" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W1",
                            "display_name": "OpenAlex Tool Hit",
                            "doi": "https://doi.org/10.1/oa",
                        }
                    ]
                },
            )
        if "esearch.fcgi" in url:
            return httpx.Response(200, json={"esearchresult": {"idlist": ["999"]}})
        if "efetch.fcgi" in url:
            return httpx.Response(
                200,
                text="""<PubmedArticleSet><PubmedArticle><MedlineCitation>
                  <PMID>999</PMID>
                  <Article><ArticleTitle>PubMed Tool Hit</ArticleTitle></Article>
                </MedlineCitation></PubmedArticle></PubmedArticleSet>""",
            )
        return httpx.Response(404)

    _patch_http(monkeypatch, handler)
    no_cache = TTLCache(ttl_seconds=0)
    oa_service = OpenAlexService(cache=no_cache)
    pm_service = PubMedService(min_interval_seconds=0.0, cache=no_cache)

    registry = ToolRegistry()
    OpenAlexTool(service=oa_service).register(registry)
    PubMedTool(service=pm_service).register(registry)

    oa_res = await registry.execute_tool("openalex_search", {"query": "AI"})
    pm_res = await registry.execute_tool("pubmed_search", {"query": "cancer"})
    assert oa_res.success is True and oa_res.data["sources"][0]["title"] == "OpenAlex Tool Hit"
    assert pm_res.success is True and pm_res.data["sources"][0]["pmid"] == "999"

    app.dependency_overrides[get_openalex_service] = lambda: oa_service
    app.dependency_overrides[get_pubmed_service] = lambda: pm_service
    try:
        client = TestClient(app)
        r1 = client.post("/api/research/openalex", json={"query": "AI"})
        r2 = client.post("/api/research/pubmed", json={"query": "cancer"})
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r1.json()["provider"] == "openalex"
        assert r2.json()["provider"] == "pubmed"
    finally:
        app.dependency_overrides.clear()
