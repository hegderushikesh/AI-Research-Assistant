"""Unit tests for ReportLab PDF report generation and download endpoint."""

from fastapi.testclient import TestClient
import pytest

from app.agents.orchestrator import AgentOrchestrator
from app.api.research import get_agent_orchestrator
from app.main import app
from app.schemas.plan import ResearchPlan, ResearchTask
from app.schemas.research import ResearchSource
from app.schemas.research_state import (
    EvidenceConclusion,
    FactStatement,
    InterpretationStatement,
    ReportSection,
    ResearchAnalysis,
    ResearchReport,
    ResearchState,
    SourceReference,
)
from app.services.pdf_service import PDFReportService
from app.tools import ToolRegistry


def _make_rich_state(num_references: int = 16) -> ResearchState:
    long_url = (
        "https://example.org/research/2025/deep/subpath/"
        + ("very-long-segment-" * 8)
        + "paper.html?utm_source=test&section=appendix"
    )
    sources = [
        ResearchSource(
            source_type="arxiv",
            title=f"Study #{i} on Retrieval & Reasoning <Special & XML>",
            url=long_url if i == 1 else f"https://arxiv.org/abs/2501.{i:05d}",
            authors=["Alice Smith", "Bob Patel"],
            published_date="2025-02-15",
            doi=f"10.1000/study.{i}",
        )
        for i in range(1, num_references + 1)
    ]
    references = [
        SourceReference(
            index=i,
            title=src.title,
            source_type=src.source_type,
            authors=src.authors,
            published_date=src.published_date,
            doi=src.doi,
            url=src.url,
        )
        for i, src in enumerate(sources, start=1)
    ]
    plan = ResearchPlan(
        research_goal="Evaluate retrieval-augmented generation architectures & trade-offs.",
        complexity="complex",
        tasks=[
            ResearchTask(
                task_id="task_1",
                description="Query arXiv for recent RAG studies",
                tool="arxiv_search",
                priority=1,
            ),
            ResearchTask(
                task_id="task_2",
                description="Query OpenAlex for citation counts",
                tool="openalex_search",
                priority=2,
                depends_on=["task_1"],
            ),
        ],
    )
    analysis = ResearchAnalysis(
        common_findings=["Hybrid retrieval improves recall across benchmarks."],
        conflicting_findings=["Optimal chunk size varies between dense and sparse setups."],
        verified_facts=[
            FactStatement(
                statement="Study #1 achieved measurable recall gains with hybrid retrieval.",
                source_urls=[long_url],
                source_titles=[sources[0].title],
            )
        ],
        interpretations=[
            InterpretationStatement(
                interpretation="Domain chunk tuning may matter more than embedding size.",
                basis="Observed variance across evaluated benchmarks.",
            )
        ],
        missing_information=["Latency measurements on low-memory CPUs remain sparse."],
        conclusions=[
            EvidenceConclusion(
                conclusion="Hybrid RAG offers reliable grounding when citations are preserved.",
                supporting_source_urls=[long_url],
            )
        ],
        source_count_analyzed=len(sources),
    )
    sections = [
        ReportSection(
            heading=f"Detailed Finding Section {i}",
            content=("Evidence-backed analysis paragraph covering multi-page layout behavior. " * 14),
        )
        for i in range(1, 7)
    ]
    report = ResearchReport(
        title="Retrieval-Augmented Generation & Tool Grounding Report",
        executive_summary="Executive summary grounded in retrieved academic sources [1][2].",
        research_methodology="Combined arXiv and OpenAlex searches with automated deduplication.",
        detailed_findings=sections,
        comparisons=["Hybrid retrieval outperformed single-retriever baselines across benchmarks."],
        limitations=["CPU-only latency profiling was limited in retrieved studies."],
        conclusion="Hybrid RAG with verified URLs reduces unsupported claims.",
        references=references,
        sections=sections,
        citations=[f"[{r.index}] {r.title}" for r in references],
        markdown="# Report",
    )
    return ResearchState(
        research_id="res_pdf_test_001",
        original_question="How does hybrid RAG compare to single-retriever baselines?",
        research_plan=plan,
        sources=sources,
        current_execution_status="completed",
        analysis=analysis,
        final_report=report,
    )


def test_pdf_service_generates_multipage_pdf_with_clickable_long_urls():
    service = PDFReportService()
    state = _make_rich_state(num_references=16)

    pdf_bytes = service.build_pdf(state)

    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes[-128:]
    # Expect multi-page output and clickable URI annotation for the long URL.
    page_count = pdf_bytes.count(b"/Type /Page\n") + pdf_bytes.count(b"/Type /Page ")
    assert page_count >= 2
    assert b"/URI (https://example.org/research/2025/deep/subpath/" in pdf_bytes


def test_pdf_service_requires_final_report_and_does_not_fabricate_refs():
    service = PDFReportService()
    no_report = ResearchState(
        research_id="res_empty",
        original_question="Unfinished",
        current_execution_status="awaiting_approval",
    )
    with pytest.raises(ValueError):
        service.build_pdf(no_report)

    empty_refs_state = ResearchState(
        research_id="res_no_refs",
        original_question="Missing sources",
        current_execution_status="completed",
        final_report=ResearchReport(
            title="Empty Sources Report",
            executive_summary="No external sources were retrieved.",
            conclusion="Unable to conclude without sources.",
            references=[],
            citations=[],
        ),
    )
    pdf_bytes = service.build_pdf(empty_refs_state)
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"/URI (" not in pdf_bytes


def test_pdf_download_endpoint_returns_409_until_ready_then_200_pdf():
    class _DummyLLM:
        pass

    orchestrator = AgentOrchestrator(_DummyLLM(), ToolRegistry())
    pending_state = ResearchState(
        research_id="res_pending_pdf",
        original_question="Pending question",
        current_execution_status="awaiting_approval",
    )
    ready_state = _make_rich_state(num_references=3)
    ready_state.research_id = "res_ready_pdf"
    orchestrator._states[pending_state.research_id] = pending_state
    orchestrator._states[ready_state.research_id] = ready_state

    app.dependency_overrides[get_agent_orchestrator] = lambda: orchestrator
    try:
        client = TestClient(app)

        early = client.get("/api/research/res_pending_pdf/report/pdf")
        assert early.status_code == 409

        ready = client.get("/api/research/res_ready_pdf/report/pdf")
        assert ready.status_code == 200
        assert ready.headers["content-type"] == "application/pdf"
        assert "attachment; filename=" in ready.headers["content-disposition"]
        assert ready.content.startswith(b"%PDF-")
    finally:
        app.dependency_overrides.clear()
