"""OpenAlex Works API integration service (free API key supported)."""

import json
import logging
from typing import Any

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.schemas.research import ResearchSearchResult
from app.services.research_http import ResearchAPIError, TTLCache, request_with_retry
from app.services.source_normalizer import normalize_openalex_work
from app.services.source_validator import filter_valid_sources

logger = logging.getLogger(__name__)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"

_openalex_cache = TTLCache(ttl_seconds=300, max_size=128)


class OpenAlexService:
    """Async client for the OpenAlex Works REST API."""

    provider = "openalex"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        mailto: str | None = None,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        cache: TTLCache | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip() or None
        self.mailto = (mailto or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.cache = cache if cache is not None else _openalex_cache

    async def search(
        self,
        *,
        query: str,
        page: int = 1,
        per_page: int = 5,
    ) -> ResearchSearchResult:
        """Search scholarly works on OpenAlex with pagination and normalized metadata."""
        clean_query = query.strip()
        cache_key = json.dumps(
            {"q": clean_query, "page": page, "per_page": per_page},
            sort_keys=True,
        )
        cached_result = self.cache.get(cache_key)
        if cached_result is not None:
            return cached_result.model_copy(update={"cached": True})

        params: dict[str, Any] = {
            "search": clean_query,
            "page": page,
            "per-page": per_page,
        }
        headers: dict[str, str] = {}
        if self.api_key:
            params["api_key"] = self.api_key
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.mailto:
            params["mailto"] = self.mailto

        logger.info(
            "Querying OpenAlex API: query=%r page=%d per_page=%d",
            clean_query,
            page,
            per_page,
        )
        response = await request_with_retry(
            provider=self.provider,
            method="GET",
            url=OPENALEX_WORKS_URL,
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
                f"Invalid JSON from OpenAlex: {exc}",
            ) from exc

        normalized = []
        for item in payload.get("results") or []:
            src = normalize_openalex_work(item)
            if src is not None:
                normalized.append(src)

        valid_sources, _ = filter_valid_sources(normalized, provider=self.provider)
        result = ResearchSearchResult(
            provider="openalex",
            query=clean_query,
            total_results=len(valid_sources),
            cached=False,
            sources=valid_sources,
        )
        self.cache.set(cache_key, result)
        return result


def get_openalex_service(settings: Settings = Depends(get_settings)) -> OpenAlexService:
    """FastAPI dependency constructing an OpenAlexService from environment settings."""
    _openalex_cache.ttl_seconds = settings.research_cache_ttl_seconds
    _openalex_cache.max_size = settings.research_cache_max_size
    return OpenAlexService(
        api_key=settings.openalex_api_key,
        mailto=settings.crossref_mailto,
        timeout_seconds=settings.research_api_timeout_seconds,
        max_retries=settings.research_api_max_retries,
        cache=_openalex_cache,
    )
