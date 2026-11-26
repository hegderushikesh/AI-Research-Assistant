"""Unit tests for ReportGenerationAgent."""

import json

import pytest

from app.agents.report_agent import ReportGenerationAgent
from app.schemas.plan import ResearchPlan
from app.schemas.research import ResearchSource
from app.schemas.research_state import EvidenceConclusion, FactStatement, ResearchAnalysis


class _MockReportLLM:
    def __init__(self, payload: dict, should_fail: bool = False) -> None:
        self._payload = payload
        self._should_fail = should_fail

    async def generate_structured_response(self, **kwargs) -> dict:
        if self._should_fail:
            raise RuntimeError("LLM unavailable")
        return {
            "model": "mock-qwen3:1.7b",
            "content": json.dumps(self._payload),
            "structured_output": self._payload,
        }


@pytest.mark.anyio
async def test_report_agent_builds_complete_report_with_grounded_references():
    plan = ResearchPlan(
        research_goal="Evaluate RAG approaches.",
        complexity="medium",
        tasks=[
            {
                "task_id": "task_1",
                "description": "Search arXiv",
                "tool": "arxiv_search",
                "priority": 1,
            },
            {
                "task_id": "task_2",
                "description": "Search web",
                "tool": "web_search",
                "priority": 2,
            },
        ],
    )
    sources = [
        ResearchSource(
            source_type="arxiv",
            title="RAG Preprint",
            url="http://arxiv.org/abs/2401.00001",
            authors=["Alice Smith"],
            published_date="2024-01-01",
            doi="10.48550/arXiv.2401.00001",
        ),
        ResearchSource(
            source_type="web",
            title="RAG Production Guide",
            url="https://example.org/rag-guide",
            published_date="2025-02-01",
        ),
    ]
    analysis = ResearchAnalysis(
        common_findings=["Dense retrieval reduces hallucinations [1]."],
        conflicting_findings=["Chunk size optima differ across benchmarks."],
        verified_facts=[
            FactStatement(
                statement="Dense retrieval reduced errors in [1].",
                source_urls=["http://arxiv.org/abs/2401.00001"],
                source_titles=["RAG Preprint"],
            )
        ],
        missing_information=["Cost benchmarks on small GPUs were unavailable."],
        conclusions=[
            EvidenceConclusion(
                conclusion="Hybrid retrieval provides strong factual grounding.",
                supporting_source_urls=["http://arxiv.org/abs/2401.00001"],
            )
        ],
        source_count_analyzed=2,
    )

    draft = {
        "title": "RAG Evaluation Report",
        "executive_summary": "RAG improves factual grounding across retrieved sources [1][2].",
        "research_methodology": "Combined arXiv preprints with web engineering reports.",
        "detailed_findings": [
            {"heading": "Retrieval Grounding", "content": "Dense retrieval lowers errors [1]."}
        ],
        "comparisons": ["Academic preprints emphasize recall while web guides focus on latency [2]."],
        "limitations": ["GPU cost telemetry was not reported."],
        "conclusion": "Hybrid RAG is effective when paired with verified source citations [1][2].",
    }

    agent = ReportGenerationAgent(_MockReportLLM(draft))
    report, llm_calls = await agent.generate_report(
        question="How effective is RAG?",
        plan=plan,
        analysis=analysis,
        sources=sources,
        errors=[],
    )

    assert llm_calls == 1
    assert report.title == "RAG Evaluation Report"
    assert report.executive_summary.startswith("RAG improves")
    assert report.research_methodology == "Combined arXiv preprints with web engineering reports."
    assert len(report.detailed_findings) == 1
    assert len(report.comparisons) == 1
    assert report.limitations == ["GPU cost telemetry was not reported."]
    assert report.conclusion.startswith("Hybrid RAG")
    assert len(report.references) == 2
    assert report.references[0].doi == "10.48550/arXiv.2401.00001"
    assert report.references[1].url == "https://example.org/rag-guide"
    assert "## Research Methodology" in report.markdown
    assert "## Detailed Findings" in report.markdown
    assert "## Comparisons" in report.markdown
    assert "## Limitations" in report.markdown
    assert "## Conclusion" in report.markdown
    assert "## References" in report.markdown


@pytest.mark.anyio
async def test_report_agent_handles_empty_sources_without_fabricating_citations():
    agent = ReportGenerationAgent(_MockReportLLM({}, should_fail=True))
    report, llm_calls = await agent.generate_report(
        question="Missing topic",
        plan=None,
        analysis=ResearchAnalysis(missing_information=["No sources retrieved."]),
        sources=[],
        errors=["Timeout"],
    )

    assert llm_calls == 0
    assert report.references == []
    assert report.citations == []
    assert "No external sources were retrieved" in report.executive_summary
    assert "## Conclusion" in report.markdown

