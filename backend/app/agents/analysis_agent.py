"""Analysis Agent that compares evidence, separates facts from interpretations, and finds gaps."""

import json
import logging

from app.schemas.research import ResearchSource
from app.schemas.research_state import (
    EvidenceConclusion,
    FactStatement,
    InterpretationStatement,
    ResearchAnalysis,
)
from app.services.llm_service import LLMServiceError, OllamaLLMService

logger = logging.getLogger(__name__)


class AnalysisAgent:
    """Analyzes collected ResearchSource items without running an uncontrolled loop."""

    agent_name = "analysis_agent"

    def __init__(self, llm_service: OllamaLLMService) -> None:
        self.llm_service = llm_service

    @staticmethod
    def _build_evidence_digest(sources: list[ResearchSource], limit: int = 20) -> str:
        """Serialize collected sources into a compact, grounded digest for analysis."""
        digest = []
        for idx, src in enumerate(sources[:limit], start=1):
            text = src.abstract or src.snippet or ""
            digest.append(
                {
                    "index": idx,
                    "source_type": src.source_type,
                    "title": src.title,
                    "authors": src.authors[:5],
                    "published_date": src.published_date,
                    "citation_count": src.citation_count,
                    "doi": src.doi,
                    "url": src.url,
                    "summary": text[:500],
                }
            )
        return json.dumps(digest, ensure_ascii=False)

    @staticmethod
    def _ground_analysis(
        analysis: ResearchAnalysis,
        sources: list[ResearchSource],
    ) -> ResearchAnalysis:
        """Filter URLs strictly to collected sources and keep legacy fields synced."""
        valid_urls = {src.url for src in sources if src.url}
        url_to_title = {src.url: src.title for src in sources if src.url}

        grounded_facts: list[FactStatement] = []
        for fact in analysis.verified_facts:
            filtered_urls = [u for u in fact.source_urls if u in valid_urls]
            if valid_urls and not filtered_urls:
                # Reject claims citing nonexistent URLs when URLs are available.
                continue
            titles = [url_to_title[u] for u in filtered_urls if u in url_to_title]
            grounded_facts.append(
                FactStatement(
                    statement=fact.statement,
                    source_urls=filtered_urls,
                    source_titles=titles or fact.source_titles,
                )
            )

        grounded_conclusions: list[EvidenceConclusion] = []
        for concl in analysis.conclusions:
            filtered_urls = [u for u in concl.supporting_source_urls if u in valid_urls]
            grounded_conclusions.append(
                EvidenceConclusion(
                    conclusion=concl.conclusion,
                    supporting_source_urls=filtered_urls,
                )
            )

        key_findings = analysis.key_findings or (
            analysis.common_findings + [f.statement for f in grounded_facts[:3]]
        )
        gaps = analysis.gaps_or_limitations or analysis.missing_information
        missing = analysis.missing_information or analysis.gaps_or_limitations

        return analysis.model_copy(
            update={
                "verified_facts": grounded_facts,
                "conclusions": grounded_conclusions,
                "key_findings": key_findings,
                "missing_information": missing,
                "gaps_or_limitations": gaps,
                "source_count_analyzed": len(sources),
            }
        )

    async def analyze(
        self,
        *,
        question: str,
        sources: list[ResearchSource],
        errors: list[str],
    ) -> tuple[ResearchAnalysis, int]:
        """Compare evidence, separate facts vs interpretations, and produce conclusions."""
        if not sources:
            gaps = ["No external sources were retrieved to answer the research question."]
            if errors:
                gaps.append(f"{len(errors)} task/API error(s) occurred during collection.")
            return (
                ResearchAnalysis(
                    common_findings=[],
                    conflicting_findings=[],
                    verified_facts=[],
                    interpretations=[],
                    missing_information=gaps,
                    conclusions=[],
                    key_findings=[],
                    themes=[],
                    gaps_or_limitations=gaps,
                    source_count_analyzed=0,
                ),
                0,
            )

        evidence_json = self._build_evidence_digest(sources)
        prompt = (
            f"Research Question: {question}\n\n"
            f"Collected Sources ({len(sources)} total):\n{evidence_json}\n\n"
            "Analyze ONLY the evidence provided above:\n"
            "1. common_findings: findings supported across multiple sources or consistently reported.\n"
            "2. conflicting_findings: contradictions or differing results across sources (empty if none).\n"
            "3. verified_facts: objective factual claims, each citing exact 'source_urls' from above.\n"
            "4. interpretations: analytical synthesis or hypotheses explicitly separated from raw facts.\n"
            "5. missing_information: unanswered aspects or evidence gaps.\n"
            "6. conclusions: evidence-supported conclusions citing exact 'supporting_source_urls'.\n"
            "7. themes: high-level recurring themes.\n"
            "Never invent facts, sources, or URLs."
        )

        try:
            result = await self.llm_service.generate_structured_response(
                prompt=prompt,
                response_schema=ResearchAnalysis,
                system_prompt=(
                    "You are a Research Analysis Agent. Compare collected evidence rigorously, "
                    "separate verified facts from interpretations, and cite only exact URLs from "
                    "the provided sources."
                ),
                temperature=0.2,
                think=False,
            )
            raw_analysis = ResearchAnalysis.model_validate(result["structured_output"])
            return self._ground_analysis(raw_analysis, sources), 1
        except (LLMServiceError, Exception) as exc:
            logger.warning("AnalysisAgent LLM synthesis failed, returning fallback digest: %s", exc)
            fallback_facts = [
                FactStatement(
                    statement=(src.abstract or src.snippet or src.title)[:250],
                    source_urls=[src.url] if src.url else [],
                    source_titles=[src.title],
                )
                for src in sources[:5]
            ]
            return (
                ResearchAnalysis(
                    common_findings=[f"Collected {len(sources)} source(s) for review."],
                    conflicting_findings=[],
                    verified_facts=fallback_facts,
                    interpretations=[
                        InterpretationStatement(
                            interpretation="Automated LLM comparison unavailable; raw source facts preserved.",
                            basis=str(exc),
                        )
                    ],
                    missing_information=[f"Analysis fallback triggered: {exc}"],
                    conclusions=[],
                    key_findings=[f"Collected {len(sources)} source(s); automated synthesis failed: {exc}"],
                    themes=[],
                    gaps_or_limitations=[f"Analysis fallback triggered: {exc}"],
                    source_count_analyzed=len(sources),
                ),
                1,
            )
