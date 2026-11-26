"""Web Research Agent handling internet search subtasks via registered web tools."""

import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from app.agents.base_research_agent import BaseResearchTaskAgent
from app.schemas.plan import ResearchTask
from app.schemas.research import ResearchSource
from app.schemas.research_state import WebFinding, WebResearchResult
from app.services.llm_service import LLMServiceError

logger = logging.getLogger(__name__)


class _WebFindingItem(BaseModel):
    claim: str
    source_url: str


class _WebFindingsDraft(BaseModel):
    findings: list[_WebFindingItem] = Field(default_factory=list)


def _parse_sources(raw_output: Any) -> list[ResearchSource]:
    """Extract ResearchSource objects from raw tool output."""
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


class WebResearchAgent(BaseResearchTaskAgent):
    """Specialist single-step agent for web search, deduplication, and finding extraction."""

    agent_name = "web_research_agent"
    supported_tools = frozenset({"web_search"})

    @staticmethod
    def deduplicate_sources(
        sources: list[ResearchSource],
    ) -> tuple[list[ResearchSource], int]:
        """Deduplicate web sources by normalized URL or title while preserving original URLs."""
        seen_urls: set[str] = set()
        seen_titles: set[str] = set()
        unique: list[ResearchSource] = []
        removed = 0

        for src in sources:
            norm_url = src.url.strip().rstrip("/").lower() if src.url else None
            norm_title = src.title.strip().lower()
            if (norm_url and norm_url in seen_urls) or (not norm_url and norm_title in seen_titles):
                removed += 1
                continue
            if norm_url:
                seen_urls.add(norm_url)
            if norm_title:
                seen_titles.add(norm_title)
            unique.append(src)

        return unique, removed

    @staticmethod
    def _fallback_findings(sources: list[ResearchSource]) -> list[WebFinding]:
        """Build deterministic findings directly from retrieved web snippets."""
        findings: list[WebFinding] = []
        for src in sources:
            claim = (src.snippet or src.abstract or src.title).strip()
            if not claim:
                continue
            findings.append(
                WebFinding(
                    claim=claim[:400],
                    source_url=src.url,
                    source_title=src.title,
                    published_date=src.published_date,
                )
            )
        return findings

    async def extract_findings(
        self,
        *,
        task: ResearchTask,
        sources: list[ResearchSource],
        use_llm: bool = True,
    ) -> tuple[list[WebFinding], int]:
        """Extract relevant, URL-grounded findings from retrieved web sources."""
        if not sources:
            return [], 0
        if not use_llm:
            return self._fallback_findings(sources), 0

        by_url = {src.url: src for src in sources if src.url}
        source_digest = [
            {
                "title": src.title,
                "url": src.url,
                "published_date": src.published_date,
                "snippet": (src.snippet or src.abstract or "")[:500],
            }
            for src in sources[:10]
            if src.url
        ]
        if not source_digest:
            return self._fallback_findings(sources), 0

        prompt = (
            f"Subtask: {task.description}\n"
            f"Web Sources:\n{json.dumps(source_digest, ensure_ascii=False)}\n\n"
            "Extract concise factual findings relevant to the subtask. Each finding MUST cite "
            "the exact 'source_url' from the supplied Web Sources. Never invent URLs or facts."
        )
        try:
            result = await self.llm_service.generate_structured_response(
                prompt=prompt,
                response_schema=_WebFindingsDraft,
                system_prompt=(
                    "Extract only facts directly supported by the provided web snippets. "
                    "Preserve exact source_url values."
                ),
                temperature=0.0,
                think=False,
            )
            draft = _WebFindingsDraft.model_validate(result["structured_output"])
            grounded: list[WebFinding] = []
            for item in draft.findings:
                matched = by_url.get(item.source_url)
                if matched is None:
                    continue
                grounded.append(
                    WebFinding(
                        claim=item.claim.strip(),
                        source_url=matched.url,
                        source_title=matched.title,
                        published_date=matched.published_date,
                    )
                )
            if grounded:
                return grounded, 1
        except (LLMServiceError, Exception) as exc:
            logger.warning("WebResearchAgent extraction fell back to snippets: %s", exc)

        return self._fallback_findings(sources), 1

    async def process_task_result(
        self,
        *,
        task: ResearchTask,
        arguments: dict[str, Any],
        raw_output: Any,
        use_llm: bool = True,
    ) -> tuple[WebResearchResult, int]:
        """Normalize, deduplicate, and extract structured findings from a web task."""
        raw_sources = _parse_sources(raw_output)
        unique_sources, duplicates_removed = self.deduplicate_sources(raw_sources)
        findings, llm_calls = await self.extract_findings(
            task=task,
            sources=unique_sources,
            use_llm=use_llm,
        )
        query_used = str(arguments.get("query") or task.description)
        return (
            WebResearchResult(
                task_id=task.task_id,
                query=query_used,
                sources=unique_sources,
                findings=findings,
                duplicates_removed=duplicates_removed,
            ),
            llm_calls,
        )
