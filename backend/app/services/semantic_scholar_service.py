"""Semantic Scholar Graph API integration service."""

import json
from typing import Any

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.schemas.research import ResearchSearchResult, ResearchSource
from app.services.research_http import ResearchAPIError, TTLCache, request_with_retry

SEMANTIC_SCHOLAR_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
PAPER_FIELDS = "title,authors,year,publicationDate,abstract,citationCount,venue,url,externalIds"

_semantic_scholar_cache = TTLCache(ttl_seconds=300, max_size=128)


class SemanticScholarService:
    """Async client for the official Semantic Scholar Graph API."""

    provider = "semantic_scholar"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        cache: TTLCache | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.cache = cache if cache is not None else _semantic_scholar_cache

    async def search(
        self,
        *,
        query: str,
        limit: int = 5,
        year: str | None = None,
    ) -> ResearchSearchResult:
        """Search scholarly papers via Semantic Scholar and normalize results."""
        clean_query = query.strip()
        cache_key = json.dumps(
            {"q": clean_query, "limit": limit, "year": year},
            sort_keys=True,
        )
        cached_result = self.cache.get(cache_key)
        if cached_result is not None:
            return cached_result.model_copy(update={"cached": True})

        params: dict[str, Any] = {
            "query": clean_query,
            "limit": limit,
            "fields": PAPER_FIELDS,
        }
        if year and year.strip():
            params["year"] = year.strip()

        headers: dict[str, str] = {}
        if self.api_key:
            headers["x-api-key"] = self.api_key

        response = await request_with_retry(
            provider=self.provider,
            method="GET",
            url=SEMANTIC_SCHOLAR_SEARCH_URL,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            headers=headers,
            params=params,
        )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ResearchAPIError(
                self.provider,
                f"Invalid JSON from Semantic Scholar: {exc}",
            ) from exc

        sources: list[ResearchSource] = []
        for item in payload.get("data") or []:
            if not isinstance(item, dict):
                continue
            title = (item.get("title") or "").strip()
            if not title:
                continue

            authors = [
                author["name"].strip()
                for author in (item.get("authors") or [])
                if isinstance(author, dict) and isinstance(author.get("name"), str) and author["name"].strip()
            ]
            external_ids = item.get("externalIds") if isinstance(item.get("externalIds"), dict) else {}
            abstract = item.get("abstract")
            pub_year = item.get("year")
            pub_date = item.get("publicationDate") or (str(pub_year) if pub_year is not None else None)

            sources.append(
                ResearchSource(
                    source_type="semantic_scholar",
                    title=title,
                    url=item.get("url"),
                    abstract=abstract,
                    snippet=abstract[:300] if isinstance(abstract, str) and abstract else None,
                    authors=authors,
                    published_date=pub_date,
                    published_year=pub_year if isinstance(pub_year, int) else None,
                    journal=item.get("venue") or None,
                    doi=external_ids.get("DOI"),
                    external_id=item.get("paperId"),
                    citation_count=item.get("citationCount"),
                    raw_metadata={"external_ids": external_ids} if external_ids else {},
                )
            )

        result = ResearchSearchResult(
            provider="semantic_scholar",
            query=clean_query,
            total_results=len(sources),
            cached=False,
            sources=sources,
        )
        self.cache.set(cache_key, result)
        return result


def get_semantic_scholar_service(
    settings: Settings = Depends(get_settings),
) -> SemanticScholarService:
    """FastAPI dependency constructing a SemanticScholarService from env settings."""
    _semantic_scholar_cache.ttl_seconds = settings.research_cache_ttl_seconds
    _semantic_scholar_cache.max_size = settings.research_cache_max_size
    return SemanticScholarService(
        api_key=settings.semantic_scholar_api_key,
        timeout_seconds=settings.research_api_timeout_seconds,
        max_retries=settings.research_api_max_retries,
        cache=_semantic_scholar_cache,
    )
