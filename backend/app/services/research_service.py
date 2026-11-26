"""Unified research service coordinating free web and academic APIs with deduplication."""

import asyncio
import logging
from typing import Any

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.schemas.research import ResearchSearchResult, ResearchSource
from app.services.arxiv_service import ArxivService, get_arxiv_service
from app.services.crossref_service import CrossrefService, get_crossref_service
from app.services.deduplication_service import deduplicate_sources
from app.services.openalex_service import OpenAlexService, get_openalex_service
from app.services.pubmed_service import PubMedService, get_pubmed_service
from app.services.research_http import ResearchAPIError
from app.services.tavily_service import TavilyService, get_tavily_service

logger = logging.getLogger(__name__)


class ResearchService:
    """Coordinates Tavily, arXiv, OpenAlex, Crossref, and PubMed with fallback and deduplication."""

    def __init__(
        self,
        *,
        tavily: TavilyService,
        arxiv: ArxivService,
        openalex: OpenAlexService,
        crossref: CrossrefService,
        pubmed: PubMedService,
    ) -> None:
        self.tavily = tavily
        self.arxiv = arxiv
        self.openalex = openalex
        self.crossref = crossref
        self.pubmed = pubmed

    async def search_providers(
        self,
        *,
        query: str,
        providers: list[str],
        max_results_per_provider: int = 5,
    ) -> dict[str, Any]:
        """Run only the selected research providers concurrently, deduplicate, and collect notices."""
        notices: list[str] = []
        raw_sources: list[ResearchSource] = []

        async def _call(name: str) -> ResearchSearchResult | None:
            try:
                if name in {"tavily", "web_search"}:
                    return await self.tavily.search(
                        query=query,
                        max_results=max_results_per_provider,
                        allow_fallback=True,
                    )
                if name in {"arxiv", "arxiv_search"}:
                    return await self.arxiv.search(
                        query=query,
                        max_results=max_results_per_provider,
                    )
                if name in {"openalex", "openalex_search"}:
                    return await self.openalex.search(
                        query=query,
                        per_page=max_results_per_provider,
                    )
                if name in {"crossref", "crossref_search"}:
                    return await self.crossref.search(
                        query=query,
                        rows=max_results_per_provider,
                    )
                if name in {"pubmed", "pubmed_search"}:
                    return await self.pubmed.search(
                        query=query,
                        max_results=max_results_per_provider,
                    )
                notices.append(f"Unknown provider '{name}' skipped.")
                return None
            except ResearchAPIError as exc:
                logger.warning("Research provider '%s' failed: %s", name, exc.message)
                notices.append(f"{name}: {exc.message}")
                return None

        results = await asyncio.gather(*(_call(p) for p in providers))
        for res in results:
            if res is None:
                continue
            if res.notice:
                notices.append(res.notice)
            raw_sources.extend(res.sources)

        unique_sources, duplicates_removed = deduplicate_sources(raw_sources)
        return {
            "query": query,
            "providers": providers,
            "sources": unique_sources,
            "total_results": len(unique_sources),
            "duplicates_removed": duplicates_removed,
            "notices": notices,
        }


def get_research_service(settings: Settings = Depends(get_settings)) -> ResearchService:
    """FastAPI dependency constructing a ResearchService with all 5 free APIs."""
    return ResearchService(
        tavily=get_tavily_service(settings),
        arxiv=get_arxiv_service(settings),
        openalex=get_openalex_service(settings),
        crossref=get_crossref_service(settings),
        pubmed=get_pubmed_service(settings),
    )
