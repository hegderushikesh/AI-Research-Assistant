"""arXiv Atom API integration service."""

import json
from typing import Literal
import xml.etree.ElementTree as ET

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.schemas.research import ResearchSearchResult, ResearchSource
from app.services.research_http import ResearchAPIError, TTLCache, request_with_retry

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

_arxiv_cache = TTLCache(ttl_seconds=300, max_size=128)


class ArxivService:
    """Async client for the official arXiv Atom search API."""

    provider = "arxiv"

    def __init__(
        self,
        *,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        cache: TTLCache | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.cache = cache if cache is not None else _arxiv_cache

    async def search(
        self,
        *,
        query: str,
        max_results: int = 5,
        sort_by: Literal["relevance", "lastUpdatedDate", "submittedDate"] = "relevance",
    ) -> ResearchSearchResult:
        """Search arXiv preprints and normalize entries into ResearchSource."""
        clean_query = query.strip()
        cache_key = json.dumps(
            {"q": clean_query, "max_results": max_results, "sort_by": sort_by},
            sort_keys=True,
        )
        cached_result = self.cache.get(cache_key)
        if cached_result is not None:
            return cached_result.model_copy(update={"cached": True})

        response = await request_with_retry(
            provider=self.provider,
            method="GET",
            url=ARXIV_API_URL,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            params={
                "search_query": f"all:{clean_query}",
                "start": 0,
                "max_results": max_results,
                "sortBy": sort_by,
                "sortOrder": "descending",
            },
        )

        try:
            root = ET.fromstring(response.text)
        except ET.ParseError as exc:
            raise ResearchAPIError(
                self.provider,
                f"Failed to parse arXiv XML response: {exc}",
            ) from exc

        sources: list[ResearchSource] = []
        for entry in root.findall("atom:entry", ATOM_NS):
            entry_url = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip() or None
            title = " ".join(
                (entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").split()
            )
            if not title and not entry_url:
                continue

            abstract = " ".join(
                (entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").split()
            ) or None
            published = (
                entry.findtext("atom:published", default="", namespaces=ATOM_NS) or ""
            ).strip() or None
            published_year = (
                int(published[:4]) if published and len(published) >= 4 and published[:4].isdigit() else None
            )

            authors = [
                name
                for author in entry.findall("atom:author", ATOM_NS)
                if (name := (author.findtext("atom:name", default="", namespaces=ATOM_NS) or "").strip())
            ]

            pdf_url = None
            for link in entry.findall("atom:link", ATOM_NS):
                if link.attrib.get("title") == "pdf":
                    pdf_url = link.attrib.get("href")
                    break

            arxiv_id = entry_url.rsplit("/", 1)[-1] if entry_url else None
            sources.append(
                ResearchSource(
                    source_type="arxiv",
                    title=title or "Untitled arXiv Paper",
                    url=entry_url,
                    pdf_url=pdf_url,
                    abstract=abstract,
                    snippet=abstract[:300] if abstract else None,
                    authors=authors,
                    published_date=published,
                    published_year=published_year,
                    external_id=arxiv_id,
                )
            )

        result = ResearchSearchResult(
            provider="arxiv",
            query=clean_query,
            total_results=len(sources),
            cached=False,
            sources=sources,
        )
        self.cache.set(cache_key, result)
        return result


def get_arxiv_service(settings: Settings = Depends(get_settings)) -> ArxivService:
    """FastAPI dependency constructing an ArxivService from environment settings."""
    _arxiv_cache.ttl_seconds = settings.research_cache_ttl_seconds
    _arxiv_cache.max_size = settings.research_cache_max_size
    return ArxivService(
        timeout_seconds=settings.research_api_timeout_seconds,
        max_retries=settings.research_api_max_retries,
        cache=_arxiv_cache,
    )
