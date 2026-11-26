"""arXiv Atom API integration service with rate-limit throttling."""

import asyncio
import json
import logging
import time
from typing import Literal
import xml.etree.ElementTree as ET

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.schemas.research import ResearchSearchResult
from app.services.research_http import ResearchAPIError, TTLCache, request_with_retry
from app.services.source_normalizer import ATOM_NS, normalize_arxiv_entry
from app.services.source_validator import filter_valid_sources

logger = logging.getLogger(__name__)

ARXIV_API_URL = "https://export.arxiv.org/api/query"

_arxiv_cache = TTLCache(ttl_seconds=300, max_size=128)


class ArxivService:
    """Async client for the official arXiv Atom search API."""

    provider = "arxiv"

    def __init__(
        self,
        *,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        min_interval_seconds: float = 3.0,
        cache: TTLCache | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self.cache = cache if cache is not None else _arxiv_cache
        self._rate_lock = asyncio.Lock()
        self._last_request_at = 0.0

    async def _respect_rate_limit(self) -> None:
        """Respect arXiv API etiquette (minimum interval between live requests)."""
        if self.min_interval_seconds <= 0:
            return
        async with self._rate_lock:
            now = time.monotonic()
            elapsed = now - self._last_request_at
            if self._last_request_at > 0 and elapsed < self.min_interval_seconds:
                await asyncio.sleep(self.min_interval_seconds - elapsed)
            self._last_request_at = time.monotonic()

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

        logger.info("Querying arXiv API: query=%r max_results=%d", clean_query, max_results)
        await self._respect_rate_limit()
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

        normalized = []
        for entry in root.findall("atom:entry", ATOM_NS):
            src = normalize_arxiv_entry(entry)
            if src is not None:
                normalized.append(src)

        valid_sources, _ = filter_valid_sources(normalized, provider=self.provider)
        result = ResearchSearchResult(
            provider="arxiv",
            query=clean_query,
            total_results=len(valid_sources),
            cached=False,
            sources=valid_sources,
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
        min_interval_seconds=settings.arxiv_min_interval_seconds,
        cache=_arxiv_cache,
    )
