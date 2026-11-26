"""Report Generation Agent producing structured, citation-grounded research reports."""

import json
import logging

from pydantic import BaseModel, Field

from app.schemas.plan import ResearchPlan
from app.schemas.research import ResearchSource
from app.schemas.research_state import (
    ReportSection,
    ResearchAnalysis,
    ResearchReport,
    SourceReference,
)
from app.services.llm_service import LLMServiceError, OllamaLLMService

logger = logging.getLogger(__name__)


class _LLMReportDraft(BaseModel):
    """Structured narrative draft returned by the LLM before citation grounding."""

    title: str
    executive_summary: str
    research_methodology: str
    detailed_findings: list[ReportSection] = Field(default_factory=list)
    comparisons: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    conclusion: str


class ReportGenerationAgent:
    """Produces a structured, citation-grounded final report in one bounded LLM call."""

    agent_name = "report_generation_agent"

    def __init__(self, llm_service: OllamaLLMService) -> None:
        self.llm_service = llm_service

    @staticmethod
    def _build_references(sources: list[ResearchSource]) -> tuple[list[SourceReference], list[str]]:
        """Build structured SourceReference entries and formatted citations strictly from sources."""
        references: list[SourceReference] = []
        citations: list[str] = []

        for idx, src in enumerate(sources, start=1):
            references.append(
                SourceReference(
                    index=idx,
                    title=src.title,
                    source_type=src.source_type,
                    authors=list(src.authors),
                    published_date=src.published_date,
                    doi=src.doi,
                    url=src.url,
                )
            )
            parts = [f"[{idx}] {src.title}"]
            if src.authors:
                parts.append(f"({', '.join(src.authors[:3])})")
            if src.published_date:
                parts.append(f"- {src.published_date}")
            if src.doi:
                parts.append(f"| DOI: {src.doi}")
            if src.url:
                parts.append(f"| {src.url}")
            citations.append(" ".join(parts))

        return references, citations

    @staticmethod
    def _format_citations(sources: list[ResearchSource]) -> list[str]:
        """Backward-compatible wrapper returning formatted citation strings."""
        _, citations = ReportGenerationAgent._build_references(sources)
        return citations

    @staticmethod
    def _render_markdown(report: ResearchReport) -> str:
        """Render all required report sections and verified references as Markdown."""
        lines = [
            f"# {report.title}",
            "",
            "## Executive Summary",
            report.executive_summary,
            "",
        ]
        if report.research_methodology:
            lines.extend(["## Research Methodology", report.research_methodology, ""])

        if report.detailed_findings:
            lines.append("## Detailed Findings")
            for section in report.detailed_findings:
                lines.extend([f"### {section.heading}", section.content, ""])
        elif report.sections:
            lines.append("## Detailed Findings")
            for section in report.sections:
                lines.extend([f"### {section.heading}", section.content, ""])

        if report.comparisons:
            lines.append("## Comparisons")
            lines.extend(f"- {item}" for item in report.comparisons)
            lines.append("")

        if report.limitations:
            lines.append("## Limitations")
            lines.extend(f"- {item}" for item in report.limitations)
            lines.append("")

        if report.conclusion:
            lines.extend(["## Conclusion", report.conclusion, ""])

        if report.citations:
            lines.append("## References")
            lines.extend(f"- {cit}" for cit in report.citations)
            lines.append("")

        return "\n".join(lines).strip()

    async def generate_report(
        self,
        *,
        question: str,
        plan: ResearchPlan | None,
        analysis: ResearchAnalysis,
        sources: list[ResearchSource],
        errors: list[str],
    ) -> tuple[ResearchReport, int]:
        """Generate a complete structured report grounded strictly in verified sources."""
        references, citations = self._build_references(sources)
        tools_used = sorted({task.tool for task in plan.tasks}) if plan else []
        default_methodology = (
            f"Executed {len(plan.tasks) if plan else 0} planned research subtask(s) across "
            f"{', '.join(tools_used) if tools_used else 'configured tools'}, analyzing "
            f"{len(sources)} retrieved source(s)."
        )

        if not sources:
            note = (
                "No external sources were retrieved during execution."
                + (f" Errors encountered: {'; '.join(errors)}" if errors else "")
            )
            finding_section = ReportSection(
                heading="Evidence Status",
                content="Insufficient verified source data to generate findings.",
            )
            report = ResearchReport(
                title=f"Research Report: {question[:80]}",
                executive_summary=note,
                research_methodology=default_methodology,
                detailed_findings=[finding_section],
                comparisons=[],
                limitations=list(analysis.missing_information or analysis.gaps_or_limitations or [note]),
                conclusion="Unable to draw evidence-backed conclusions because no sources were retrieved.",
                references=[],
                sections=[finding_section],
                citations=[],
            )
            report.markdown = self._render_markdown(report)
            return report, 0

        source_summaries = [
            {
                "index": idx,
                "title": src.title,
                "source_type": src.source_type,
                "published_date": src.published_date,
                "citation_count": src.citation_count,
                "doi": src.doi,
                "url": src.url,
                "snippet": (src.abstract or src.snippet or "")[:180],
            }
            for idx, src in enumerate(sources[:8], start=1)
        ]

        analysis_digest = {
            "common_findings": analysis.common_findings[:5],
            "conflicting_findings": analysis.conflicting_findings[:4],
            "verified_facts": [f.model_dump() for f in analysis.verified_facts[:6]],
            "interpretations": [i.model_dump() for i in analysis.interpretations[:4]],
            "missing_information": analysis.missing_information[:4],
            "conclusions": [c.model_dump() for c in analysis.conclusions[:3]],
        }

        prompt = (
            f"Research Question: {question}\n"
            f"Research Goal: {plan.research_goal if plan else question}\n"
            f"Tools Used: {', '.join(tools_used) if tools_used else 'N/A'}\n\n"
            f"Structured Analysis:\n{json.dumps(analysis_digest, ensure_ascii=False)}\n\n"
            f"Verified Sources:\n{json.dumps(source_summaries, ensure_ascii=False)}\n\n"
            "Write a concise, structured research report containing:\n"
            "- title\n"
            "- executive_summary (2-3 sentences)\n"
            "- research_methodology (1-2 sentences)\n"
            "- detailed_findings (2-3 concise sections citing [1], [2], etc.)\n"
            "- comparisons (short bullet points)\n"
            "- limitations (short bullet points)\n"
            "- conclusion (2-3 sentences grounded solely in verified findings)\n"
            "Never invent facts, URLs, or citations."
        )

        try:
            result = await self.llm_service.generate_structured_response(
                prompt=prompt,
                response_schema=_LLMReportDraft,
                system_prompt=(
                    "You are a Research Report Generation Agent. Synthesize a factual, "
                    "well-structured report strictly from the supplied analysis and verified sources."
                ),
                temperature=0.2,
                think=False,
            )
            draft = _LLMReportDraft.model_validate(result["structured_output"])
            limitations = draft.limitations or list(
                analysis.missing_information or analysis.gaps_or_limitations
            )
            report = ResearchReport(
                title=draft.title,
                executive_summary=draft.executive_summary,
                research_methodology=draft.research_methodology or default_methodology,
                detailed_findings=draft.detailed_findings,
                comparisons=draft.comparisons,
                limitations=limitations,
                conclusion=draft.conclusion,
                references=references,
                sections=draft.detailed_findings,
                citations=citations,
            )
            report.markdown = self._render_markdown(report)
            return report, 1
        except (LLMServiceError, Exception) as exc:
            logger.warning("ReportGenerationAgent fell back to deterministic report: %s", exc)
            findings_list = analysis.common_findings or analysis.key_findings
            fallback_section = ReportSection(
                heading="Key Findings",
                content="\n".join(f"- {f}" for f in findings_list)
                or "Automated narrative generation failed; verified sources are listed below.",
            )
            report = ResearchReport(
                title=f"Research Report: {question[:80]}",
                executive_summary=(
                    f"Collected {len(sources)} source(s). "
                    + ("; ".join(findings_list[:3]) or "See references below.")
                ),
                research_methodology=default_methodology,
                detailed_findings=[fallback_section],
                comparisons=list(analysis.conflicting_findings),
                limitations=list(analysis.missing_information or analysis.gaps_or_limitations),
                conclusion=(
                    "; ".join(c.conclusion for c in analysis.conclusions[:2])
                    or "Refer to the verified references below."
                ),
                references=references,
                sections=[fallback_section],
                citations=citations,
            )
            report.markdown = self._render_markdown(report)
            return report, 1
