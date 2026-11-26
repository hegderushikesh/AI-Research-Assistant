"""Tavily Web Search API integration service with credit-exhaustion fallback guard."""

import json
import logging
import time
from typing import Any, Literal

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.schemas.research import ResearchSearchResult
from app.services.research_http import (
    ResearchAPIError,
    ResearchConfigError,
    ResearchRateLimitError,
    TTLCache,
    request_with_retry,
)
from app.services.source_normalizer import normalize_tavily_result
from app.services.source_validator import filter_valid_sources

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

_tavily_cache = TTLCache(ttl_seconds=300, max_size=128)
_CIRCUIT_STATE: dict[str, Any] = {"until": 0.0, "reason": None}


class TavilyService:
    """Async client for the official Tavily Web Search REST API."""

    provider = "tavily"

    def __init__(
        self,
        *,
        api_key: str | None,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        cooldown_seconds: float = 600.0,
        cache: TTLCache | None = None,
        circuit_state: dict[str, Any] | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self.cache = cache if cache is not None else _tavily_cache
        self._circuit = circuit_state if circuit_state is not None else _CIRCUIT_STATE

    def is_available(self) -> tuple[bool, str | None]:
        """Return (True, None) when Tavily is configured and circuit breaker is closed."""
        if not self.api_key:
            return False, "TAVILY_API_KEY is not configured."
        until = self._circuit.get("until") or 0.0
        if time.monotonic() < until:
            return False, self._circuit.get("reason") or "Tavily temporarily unavailable."
        return True, None

    def mark_unavailable(self, reason: str) -> None:
        """Open the Tavily circuit breaker so exhausted/failing credits aren't retried."""
        self._circuit["until"] = time.monotonic() + self.cooldown_seconds
        self._circuit["reason"] = reason
        logger.warning("Tavily marked unavailable for %.0fs: %s", self.cooldown_seconds, reason)

    def reset_circuit(self) -> None:
        """Reset Tavily circuit breaker state."""
        self._circuit["until"] = 0.0
        self._circuit["reason"] = None

    @staticmethod
    def _is_credit_or_auth_failure(exc: ResearchAPIError) -> bool:
        msg = exc.message.lower()
        return (
            isinstance(exc, ResearchRateLimitError)
            or exc.status_code in {401, 402, 403, 429}
            or any(
                marker in msg
                for marker in ("401", "402", "403", "429", "credit", "quota", "limit", "unauthorized")
            )
        )

    async def search(
        self,
        *,
        query: str,
        max_results: int = 5,
        search_depth: Literal["basic", "advanced"] = "basic",
        topic: Literal["general", "news"] = "general",
        include_published_date: bool = True,
        allow_fallback: bool = False,
    ) -> ResearchSearchResult:
        """Search the web via Tavily, honoring credit/downtime fallback when enabled."""
        if not self.api_key:
            reason = "TAVILY_API_KEY is not configured. General web search is unavailable."
            if allow_fallback:
                return ResearchSearchResult(
                    provider="tavily",
                    query=query.strip(),
                    total_results=0,
                    available=False,
                    notice=reason,
                    sources=[],
                )
            raise ResearchConfigError(
                self.provider,
                "TAVILY_API_KEY is not configured. Set it in your environment or .env file.",
            )

        available, reason = self.is_available()
        if not available:
            notice = (
                f"General web search (Tavily) is currently skipped: {reason} "
                "Continue with academic APIs where applicable."
            )
            if allow_fallback:
                return ResearchSearchResult(
                    provider="tavily",
                    query=query.strip(),
                    total_results=0,
                    available=False,
                    notice=notice,
                    sources=[],
                )
            raise ResearchAPIError(self.provider, notice, status_code=503)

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

        logger.info("Querying Tavily API: query=%r max_results=%d", clean_query, max_results)
        try:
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
        except ResearchAPIError as exc:
            if self._is_credit_or_auth_failure(exc):
                self.mark_unavailable(
                    "Tavily API credits exhausted or authorization failed."
                )
            else:
                logger.warning("Tavily search failed: %s", exc.message)

            if allow_fallback:
                return ResearchSearchResult(
                    provider="tavily",
                    query=clean_query,
                    total_results=0,
                    available=False,
                    notice=(
                        f"General web search (Tavily) is unavailable ({exc.message}). "
                        "Academic search remains active, though it is not a replacement for live web search."
                    ),
                    sources=[],
                )
            raise

        try:
            payload = response.json()
        except ValueError as exc:
            raise ResearchAPIError(self.provider, f"Invalid JSON from Tavily: {exc}") from exc

        normalized = []
        for item in payload.get("results") or []:
            src = normalize_tavily_result(item)
            if src is not None:
                normalized.append(src)

        valid_sources, _ = filter_valid_sources(normalized, provider=self.provider)
        result = ResearchSearchResult(
            provider="tavily",
            query=clean_query,
            total_results=len(valid_sources),
            cached=False,
            available=True,
            sources=valid_sources,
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
