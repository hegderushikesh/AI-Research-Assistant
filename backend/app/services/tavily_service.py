"""Tavily Web Search API integration service."""

from email.utils import parsedate_to_datetime
import json
from typing import Literal

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.schemas.research import ResearchSearchResult, ResearchSource
from app.services.research_http import (
    ResearchAPIError,
    ResearchConfigError,
    TTLCache,
    request_with_retry,
)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

_tavily_cache = TTLCache(ttl_seconds=300, max_size=128)


def _extract_year(published_date: str | None) -> int | None:
    """Best-effort year extraction from RFC/ISO date strings without guessing."""
    if not published_date:
        return None
    stripped = published_date.strip()
    if len(stripped) >= 4 and stripped[:4].isdigit():
        return int(stripped[:4])
    try:
        return parsedate_to_datetime(stripped).year
    except (TypeError, ValueError):
        return None


class TavilyService:
    """Async client for the official Tavily Web Search REST API."""

    provider = "tavily"

    def __init__(
        self,
        *,
        api_key: str | None,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        cache: TTLCache | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.cache = cache if cache is not None else _tavily_cache

    async def search(
        self,
        *,
        query: str,
        max_results: int = 5,
        search_depth: Literal["basic", "advanced"] = "basic",
        topic: Literal["general", "news"] = "general",
        include_published_date: bool = True,
    ) -> ResearchSearchResult:
        """Search the web via Tavily and normalize results to ResearchSource."""
        if not self.api_key:
            raise ResearchConfigError(
                self.provider,
                "TAVILY_API_KEY is not configured. Set it in your environment or .env file.",
            )

        clean_query = query.strip()
        cache_key = json.dumps(
            {
                "q": clean_query,
                "max_results": max_results,
                "search_depth": search_depth,
                "topic": topic,
                "include_published_date": include_published_date,
            },
            sort_keys=True,
        )
        cached_result = self.cache.get(cache_key)
        if cached_result is not None:
            return cached_result.model_copy(update={"cached": True})

        response = await request_with_retry(
            provider=self.provider,
            method="POST",
            url=TAVILY_SEARCH_URL,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json_body={
                "query": clean_query,
                "max_results": max_results,
                "search_depth": search_depth,
                "topic": topic,
                "include_published_date": include_published_date,
            },
        )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ResearchAPIError(self.provider, f"Invalid JSON from Tavily: {exc}") from exc

        sources: list[ResearchSource] = []
        for item in payload.get("results") or []:
            if not isinstance(item, dict):
                continue
            url = item.get("url")
            title = (item.get("title") or url or "").strip()
            if not title and not url:
                continue
            published_date = item.get("published_date")
            sources.append(
                ResearchSource(
                    source_type="web",
                    title=title or "Untitled Result",
                    url=url,
                    snippet=item.get("content"),
                    published_date=published_date,
                    published_year=_extract_year(published_date),
                    score=item.get("score"),
                    external_id=item.get("id"),
                    raw_metadata={
                        key: item[key]
                        for key in ("favicon",)
                        if item.get(key) is not None
                    },
                )
            )

        result = ResearchSearchResult(
            provider="tavily",
            query=clean_query,
            total_results=len(sources),
            cached=False,
            sources=sources,
        )
        self.cache.set(cache_key, result)
        return result


def get_tavily_service(settings: Settings = Depends(get_settings)) -> TavilyService:
    """FastAPI dependency constructing a TavilyService from environment settings."""
    _tavily_cache.ttl_seconds = settings.research_cache_ttl_seconds
    _tavily_cache.max_size = settings.research_cache_max_size
    return TavilyService(
        api_key=settings.tavily_api_key,
        timeout_seconds=settings.research_api_timeout_seconds,
        max_retries=settings.research_api_max_retries,
        cache=_tavily_cache,
    )
