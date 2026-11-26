"""Crossref Works REST API integration service."""

import json
import logging
from typing import Any

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.schemas.research import ResearchSearchResult
from app.services.research_http import ResearchAPIError, TTLCache, request_with_retry
from app.services.source_normalizer import normalize_crossref_work
from app.services.source_validator import filter_valid_sources

logger = logging.getLogger(__name__)

CROSSREF_WORKS_URL = "https://api.crossref.org/works"

_crossref_cache = TTLCache(ttl_seconds=300, max_size=128)


class CrossrefService:
    """Async client for the official Crossref Works API."""

    provider = "crossref"

    def __init__(
        self,
        *,
        mailto: str | None = None,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        cache: TTLCache | None = None,
    ) -> None:
        self.mailto = (mailto or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.cache = cache if cache is not None else _crossref_cache

    async def search(
        self,
        *,
        query: str | None = None,
        doi: str | None = None,
        rows: int = 5,
    ) -> ResearchSearchResult:
        """Look up a specific DOI or search bibliographic works on Crossref."""
        clean_doi = (doi or "").strip() or None
        clean_query = (query or "").strip() or None
        if not clean_doi and not clean_query:
            raise ValueError("Either 'query' or 'doi' must be provided.")

        display_query = clean_doi or clean_query or ""
        cache_key = json.dumps(
            {"doi": clean_doi, "query": clean_query, "rows": rows},
            sort_keys=True,
        )
        cached_result = self.cache.get(cache_key)
        if cached_result is not None:
            return cached_result.model_copy(update={"cached": True})

        headers: dict[str, str] = {}
        if self.mailto:
            headers["User-Agent"] = f"AIResearchAssistant/0.1.0 (mailto:{self.mailto})"

        logger.info("Querying Crossref API: query=%r doi=%r rows=%d", clean_query, clean_doi, rows)
        if clean_doi:
            params: dict[str, Any] = {"mailto": self.mailto} if self.mailto else {}
            try:
                response = await request_with_retry(
                    provider=self.provider,
                    method="GET",
                    url=f"{CROSSREF_WORKS_URL}/{clean_doi}",
                    timeout_seconds=self.timeout_seconds,
                    max_retries=self.max_retries,
                    headers=headers,
                    params=params or None,
                )
            except ResearchAPIError as exc:
                if exc.status_code == 404:
                    empty = ResearchSearchResult(
                        provider="crossref",
                        query=display_query,
                        total_results=0,
                        cached=False,
                        sources=[],
                    )
                    self.cache.set(cache_key, empty)
                    return empty
                raise
            raw_items = [response.json().get("message") or {}]
        else:
            params = {"query": clean_query, "rows": rows}
            if self.mailto:
                params["mailto"] = self.mailto
            response = await request_with_retry(
                provider=self.provider,
                method="GET",
                url=CROSSREF_WORKS_URL,
                timeout_seconds=self.timeout_seconds,
                max_retries=self.max_retries,
                headers=headers,
                params=params,
            )
            try:
                raw_items = (response.json().get("message") or {}).get("items") or []
            except ValueError as exc:
                raise ResearchAPIError(
                    self.provider,
                    f"Invalid JSON from Crossref: {exc}",
                ) from exc

        normalized = []
        for item in raw_items:
            src = normalize_crossref_work(item)
            if src is not None:
                normalized.append(src)

        valid_sources, _ = filter_valid_sources(normalized, provider=self.provider)
        result = ResearchSearchResult(
            provider="crossref",
            query=display_query,
            total_results=len(valid_sources),
            cached=False,
            sources=valid_sources,
        )
        self.cache.set(cache_key, result)
        return result


def get_crossref_service(settings: Settings = Depends(get_settings)) -> CrossrefService:
    """FastAPI dependency constructing a CrossrefService from environment settings."""
    _crossref_cache.ttl_seconds = settings.research_cache_ttl_seconds
    _crossref_cache.max_size = settings.research_cache_max_size
    return CrossrefService(
        mailto=settings.crossref_mailto,
        timeout_seconds=settings.research_api_timeout_seconds,
        max_retries=settings.research_api_max_retries,
        cache=_crossref_cache,
    )
