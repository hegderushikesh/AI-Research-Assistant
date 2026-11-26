"""Crossref Works REST API integration service."""

import json
from typing import Any

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.schemas.research import ResearchSearchResult, ResearchSource
from app.services.research_http import ResearchAPIError, TTLCache, request_with_retry

CROSSREF_WORKS_URL = "https://api.crossref.org/works"

_crossref_cache = TTLCache(ttl_seconds=300, max_size=128)


def _extract_publication_date(item: dict[str, Any]) -> tuple[str | None, int | None]:
    """Extract ISO-like date string and year from Crossref date-parts."""
    for field in ("published", "published-print", "published-online", "issued"):
        date_obj = item.get(field)
        if not isinstance(date_obj, dict):
            continue
        date_parts = date_obj.get("date-parts")
        if not (isinstance(date_parts, list) and date_parts and isinstance(date_parts[0], list)):
            continue
        parts = [p for p in date_parts[0] if isinstance(p, int)]
        if not parts:
            continue
        year = parts[0]
        if len(parts) >= 3:
            return f"{parts[0]:04d}-{parts[1]:02d}-{parts[2]:02d}", year
        if len(parts) == 2:
            return f"{parts[0]:04d}-{parts[1]:02d}", year
        return f"{parts[0]:04d}", year
    return None, None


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

    @staticmethod
    def _normalize_work(item: dict[str, Any]) -> ResearchSource | None:
        """Convert a Crossref work JSON object into a normalized ResearchSource."""
        titles = item.get("title") or []
        doi = item.get("DOI")
        title = titles[0].strip() if titles and isinstance(titles[0], str) else ""
        if not title and not doi:
            return None

        containers = item.get("container-title") or []
        journal = containers[0].strip() if containers and isinstance(containers[0], str) else None

        authors: list[str] = []
        for author in item.get("author") or []:
            if not isinstance(author, dict):
                continue
            full_name = " ".join(
                part.strip()
                for part in (author.get("given"), author.get("family"))
                if isinstance(part, str) and part.strip()
            )
            if not full_name and isinstance(author.get("name"), str):
                full_name = author["name"].strip()
            if full_name:
                authors.append(full_name)

        published_date, published_year = _extract_publication_date(item)

        return ResearchSource(
            source_type="crossref",
            title=title or doi or "Untitled Crossref Record",
            url=item.get("URL"),
            authors=authors,
            published_date=published_date,
            published_year=published_year,
            journal=journal,
            publisher=item.get("publisher"),
            doi=doi,
            external_id=doi,
            citation_count=item.get("is-referenced-by-count"),
            raw_metadata={
                key: item[key]
                for key in ("type", "volume", "issue", "page")
                if item.get(key) is not None
            },
        )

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

        sources: list[ResearchSource] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            normalized = self._normalize_work(item)
            if normalized is not None:
                sources.append(normalized)

        result = ResearchSearchResult(
            provider="crossref",
            query=display_query,
            total_results=len(sources),
            cached=False,
            sources=sources,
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
