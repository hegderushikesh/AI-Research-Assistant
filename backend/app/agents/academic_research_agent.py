"""Academic Research Agent handling arXiv, Semantic Scholar, and Crossref subtasks."""

import math
import re
from typing import Any

from app.agents.base_research_agent import BaseResearchTaskAgent
from app.schemas.plan import ResearchTask
from app.schemas.research import ResearchSource
from app.schemas.research_state import AcademicResearchResult, RankedAcademicPaper
from app.services.deduplication_service import deduplicate_sources

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) > 2}


def _parse_sources(raw_output: Any) -> list[ResearchSource]:
    """Extract ResearchSource objects from raw academic tool output."""
    if not isinstance(raw_output, dict):
        return []
    parsed: list[ResearchSource] = []
    for item in raw_output.get("sources") or []:
        if isinstance(item, ResearchSource):
            parsed.append(item)
        elif isinstance(item, dict):
            try:
                parsed.append(ResearchSource.model_validate(item))
            except Exception:
                continue
    return parsed


class AcademicResearchAgent(BaseResearchTaskAgent):
    """Specialist agent for scholarly retrieval, deduplication, and relevance ranking."""

    agent_name = "academic_research_agent"
    supported_tools = frozenset(
        {
            "arxiv_search",
            "openalex_search",
            "crossref_search",
            "pubmed_search",
            "semantic_scholar_search",
        }
    )

    @staticmethod
    def score_relevance(source: ResearchSource, query_text: str) -> float:
        """Compute deterministic relevance score from query overlap, citations, and recency."""
        query_tokens = _tokenize(query_text)
        title_tokens = _tokenize(source.title)
        abstract_tokens = _tokenize(source.abstract or source.snippet or "")

        if query_tokens:
            title_overlap = len(query_tokens & title_tokens) / len(query_tokens)
            abstract_overlap = len(query_tokens & abstract_tokens) / len(query_tokens)
        else:
            title_overlap = 0.0
            abstract_overlap = 0.0

        citation_boost = (
            math.log1p(source.citation_count) * 0.15
            if isinstance(source.citation_count, int) and source.citation_count > 0
            else 0.0
        )
        recency_boost = (
            max(0, source.published_year - 2000) * 0.01
            if isinstance(source.published_year, int)
            else 0.0
        )
        score = (title_overlap * 3.0) + (abstract_overlap * 1.5) + citation_boost + recency_boost
        return round(score, 4)

    def deduplicate_and_rank(
        self,
        sources: list[ResearchSource],
        *,
        query_text: str,
    ) -> tuple[list[RankedAcademicPaper], list[ResearchSource], int]:
        """Deduplicate retrieved papers while preserving original metadata, then rank."""
        unique, duplicates_removed = deduplicate_sources(sources)

        scored = sorted(
            unique,
            key=lambda src: (
                self.score_relevance(src, query_text),
                src.citation_count or 0,
                src.published_year or 0,
            ),
            reverse=True,
        )

        ranked_papers = [
            RankedAcademicPaper(
                rank=idx,
                relevance_score=self.score_relevance(src, query_text),
                source=src,
            )
            for idx, src in enumerate(scored, start=1)
        ]
        return ranked_papers, scored, duplicates_removed

    def process_task_result(
        self,
        *,
        task: ResearchTask,
        original_question: str,
        arguments: dict[str, Any],
        raw_output: Any,
    ) -> AcademicResearchResult:
        """Normalize and rank scholarly papers retrieved by a registered academic tool."""
        raw_sources = _parse_sources(raw_output)
        query_used = str(arguments.get("query") or arguments.get("doi") or task.description)
        ranking_query = f"{original_question} {query_used}".strip()

        ranked_papers, ranked_sources, duplicates_removed = self.deduplicate_and_rank(
            raw_sources,
            query_text=ranking_query,
        )
        return AcademicResearchResult(
            task_id=task.task_id,
            query=query_used,
            tools_queried=[task.tool],
            papers=ranked_papers,
            sources=ranked_sources,
            duplicates_removed=duplicates_removed,
        )

    async def search_papers(
        self,
        *,
        query: str,
        max_results: int = 5,
    ) -> AcademicResearchResult:
        """Query registered arXiv and Semantic Scholar tools, deduplicate, and rank."""
        combined_sources: list[ResearchSource] = []
        tools_queried: list[str] = []

        if self.registry.has_tool("arxiv_search"):
            tools_queried.append("arxiv_search")
            arxiv_res = await self.registry.execute_tool(
                "arxiv_search",
                {"query": query, "max_results": max_results},
            )
            if arxiv_res.success:
                combined_sources.extend(_parse_sources(arxiv_res.data))

        if self.registry.has_tool("openalex_search"):
            tools_queried.append("openalex_search")
            oa_res = await self.registry.execute_tool(
                "openalex_search",
                {"query": query, "per_page": max_results},
            )
            if oa_res.success:
                combined_sources.extend(_parse_sources(oa_res.data))

        if self.registry.has_tool("pubmed_search"):
            tools_queried.append("pubmed_search")
            pm_res = await self.registry.execute_tool(
                "pubmed_search",
                {"query": query, "max_results": max_results},
            )
            if pm_res.success:
                combined_sources.extend(_parse_sources(pm_res.data))

        if self.registry.has_tool("semantic_scholar_search"):
            tools_queried.append("semantic_scholar_search")
            s2_res = await self.registry.execute_tool(
                "semantic_scholar_search",
                {"query": query, "limit": max_results},
            )
            if s2_res.success:
                combined_sources.extend(_parse_sources(s2_res.data))

        ranked_papers, ranked_sources, duplicates_removed = self.deduplicate_and_rank(
            combined_sources,
            query_text=query,
        )
        return AcademicResearchResult(
            task_id="direct_academic_search",
            query=query,
            tools_queried=tools_queried,
            papers=ranked_papers,
            sources=ranked_sources,
            duplicates_removed=duplicates_removed,
        )
