"""PubMed E-utilities API integration service (ESearch + EFetch XML)."""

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
from app.services.source_normalizer import normalize_pubmed_article
from app.services.source_validator import filter_valid_sources

logger = logging.getLogger(__name__)

PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

_pubmed_cache = TTLCache(ttl_seconds=300, max_size=128)


class PubMedService:
    """Async client for NCBI PubMed E-utilities (no API key required)."""

    provider = "pubmed"

    def __init__(
        self,
        *,
        email: str | None = None,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        min_interval_seconds: float = 0.35,
        cache: TTLCache | None = None,
    ) -> None:
        self.email = (email or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self.cache = cache if cache is not None else _pubmed_cache
        self._rate_lock = asyncio.Lock()
        self._last_request_at = 0.0

    async def _respect_rate_limit(self) -> None:
        """Throttle public NCBI requests to stay well under 3 requests/sec."""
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
        sort: Literal["relevance", "pub_date"] = "relevance",
    ) -> ResearchSearchResult:
        """Search PubMed via ESearch and fetch article metadata via EFetch XML."""
        clean_query = query.strip()
        cache_key = json.dumps(
            {"q": clean_query, "max_results": max_results, "sort": sort},
            sort_keys=True,
        )
        cached_result = self.cache.get(cache_key)
        if cached_result is not None:
            return cached_result.model_copy(update={"cached": True})

        base_params: dict[str, str] = {"db": "pubmed", "tool": "ai_research_assistant"}
        if self.email:
            base_params["email"] = self.email

        logger.info("Querying PubMed ESearch: query=%r max_results=%d", clean_query, max_results)
        await self._respect_rate_limit()
        esearch_resp = await request_with_retry(
            provider=self.provider,
            method="GET",
            url=PUBMED_ESEARCH_URL,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            params={
                **base_params,
                "term": clean_query,
                "retmax": max_results,
                "sort": sort,
                "retmode": "json",
            },
        )

        try:
            id_list = (esearch_resp.json().get("esearchresult") or {}).get("idlist") or []
        except ValueError as exc:
            raise ResearchAPIError(
                self.provider,
                f"Invalid JSON from PubMed ESearch: {exc}",
            ) from exc

        if not id_list:
            empty = ResearchSearchResult(
                provider="pubmed",
                query=clean_query,
                total_results=0,
                cached=False,
                sources=[],
            )
            self.cache.set(cache_key, empty)
            return empty

        await self._respect_rate_limit()
        efetch_resp = await request_with_retry(
            provider=self.provider,
            method="GET",
            url=PUBMED_EFETCH_URL,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            params={
                **base_params,
                "id": ",".join(str(pid) for pid in id_list[:max_results]),
                "retmode": "xml",
            },
        )

        try:
            root = ET.fromstring(efetch_resp.text)
        except ET.ParseError as exc:
            raise ResearchAPIError(
                self.provider,
                f"Failed to parse PubMed EFetch XML: {exc}",
            ) from exc

        normalized = []
        for article in root.findall(".//PubmedArticle"):
            src = normalize_pubmed_article(article)
            if src is not None:
                normalized.append(src)

        valid_sources, _ = filter_valid_sources(normalized, provider=self.provider)
        result = ResearchSearchResult(
            provider="pubmed",
            query=clean_query,
            total_results=len(valid_sources),
            cached=False,
            sources=valid_sources,
        )
        self.cache.set(cache_key, result)
        return result


def get_pubmed_service(settings: Settings = Depends(get_settings)) -> PubMedService:
    """FastAPI dependency constructing a PubMedService from environment settings."""
    _pubmed_cache.ttl_seconds = settings.research_cache_ttl_seconds
    _pubmed_cache.max_size = settings.research_cache_max_size
    return PubMedService(
        email=settings.pubmed_email or settings.crossref_mailto,
        timeout_seconds=settings.research_api_timeout_seconds,
        max_retries=settings.research_api_max_retries,
        cache=_pubmed_cache,
    )
