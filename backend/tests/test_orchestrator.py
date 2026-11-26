"""Unit tests for AgentOrchestrator coordination, concurrency, retries, limits, and cancellation."""

import asyncio
import json
import logging

from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
import pytest

from app.agents.orchestrator import AgentOrchestrator, ResearchRunStateError
from app.api.research import get_agent_orchestrator
from app.main import app
from app.schemas.plan import ResearchPlan
from app.schemas.research import ResearchSearchResult, ResearchSource
from app.schemas.research_state import ResearchAnalysis
from app.tools import BaseTool, ToolRegistry


class QueryInput(BaseModel):
    query: str = Field(..., min_length=1)


class StubArxivTool(BaseTool):
    name = "arxiv_search"
    description = "Stub arXiv search"
    input_schema = QueryInput

    def __init__(self, delay: float = 0.0, fail_times: int = 0, error_msg: str = "boom") -> None:
        super().__init__()
        self.delay = delay
        self.fail_times = fail_times
        self.error_msg = error_msg
        self.call_count = 0
        self.active_now = 0
        self.max_concurrent = 0

    async def execute(self, params: QueryInput) -> dict:
        self.call_count += 1
        self.active_now += 1
        self.max_concurrent = max(self.max_concurrent, self.active_now)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.call_count <= self.fail_times:
                raise RuntimeError(self.error_msg)
            return ResearchSearchResult(
                provider="arxiv",
                query=params.query,
                total_results=1,
                sources=[
                    ResearchSource(
                        source_type="arxiv",
                        title=f"Paper for {params.query}",
                        url="http://arxiv.org/abs/2501.00001v1",
                        authors=["Alice Smith"],
                        published_date="2025-01-01",
                        abstract="Sample abstract.",
                    )
                ],
            ).model_dump()
        finally:
            self.active_now -= 1


class StubWebTool(BaseTool):
    name = "web_search"
    description = "Stub web search"
    input_schema = QueryInput

    def __init__(self, delay: float = 0.0, sibling: StubArxivTool | None = None) -> None:
        super().__init__()
        self.delay = delay
        self.sibling = sibling
        self.call_count = 0
        self.saw_sibling_active = False

    async def execute(self, params: QueryInput) -> dict:
        self.call_count += 1
        if self.sibling and self.sibling.active_now > 0:
            self.saw_sibling_active = True
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.sibling and self.sibling.active_now > 0:
            self.saw_sibling_active = True
        return ResearchSearchResult(
            provider="tavily",
            query=params.query,
            total_results=1,
            sources=[
                ResearchSource(
                    source_type="web",
                    title=f"Web result for {params.query}",
                    url="https://example.org/web-article",
                    snippet="Sample web snippet.",
                    published_date="2025-02-01",
                )
            ],
        ).model_dump()


class StubSemanticScholarTool(BaseTool):
    name = "semantic_scholar_search"
    description = "Stub Semantic Scholar search"
    input_schema = QueryInput

    def __init__(self) -> None:
        super().__init__()
        self.call_count = 0

    async def execute(self, params: QueryInput) -> dict:
        self.call_count += 1
        return ResearchSearchResult(
            provider="semantic_scholar",
            query=params.query,
            total_results=1,
            sources=[
                ResearchSource(
                    source_type="semantic_scholar",
                    title="Peer-Reviewed RAG Study",
                    url="https://www.semanticscholar.org/paper/123",
                    citation_count=42,
                    published_year=2024,
                )
            ],
        ).model_dump()


class MockStructuredLLM:
    """Deterministic fake LLM routing structured responses by schema title/type."""

    def __init__(self, plan_payload: dict) -> None:
        self.plan_payload = plan_payload
        self.calls: list[str] = []

    async def generate_structured_response(self, *, response_schema, **kwargs) -> dict:
        schema_name = (
            response_schema.__name__
            if isinstance(response_schema, type)
            else str(response_schema.get("title", "dict"))
        )
        self.calls.append(schema_name)

        if schema_name == "ResearchPlan":
            payload = self.plan_payload
        elif schema_name == "ResearchAnalysis":
            payload = ResearchAnalysis(
                key_findings=["RAG improves factual grounding."],
                themes=["Retrieval architectures"],
                gaps_or_limitations=[],
                source_count_analyzed=1,
            ).model_dump()
        elif schema_name == "_WebFindingsDraft":
            payload = {
                "findings": [
                    {
                        "claim": "RAG web benchmark shows improved grounding.",
                        "source_url": "https://example.org/web-article",
                    }
                ]
            }
        elif schema_name == "_LLMReportDraft":
            payload = {
                "title": "RAG Architecture Synthesis",
                "executive_summary": "Findings grounded in retrieved academic and web sources [1].",
                "research_methodology": "Queried arXiv, Semantic Scholar, and Tavily web search.",
                "detailed_findings": [
                    {"heading": "Overview", "content": "Evidence summary [1][2]."}
                ],
                "comparisons": ["Academic and web sources align on grounding gains."],
                "limitations": ["Small sample of retrieved sources."],
                "conclusion": "RAG improves factual accuracy across evaluated sources.",
            }
        else:
            payload = {"query": "concise query"}

        return {
            "model": "mock-qwen3:1.7b",
            "content": json.dumps(payload),
            "structured_output": payload,
        }


def _build_three_task_plan() -> dict:
    return ResearchPlan(
        research_goal="Compare RAG papers and web benchmarks.",
        complexity="complex",
        tasks=[
            {
                "task_id": "task_1",
                "description": "Search arXiv for RAG preprints",
                "tool": "arxiv_search",
                "priority": 1,
                "depends_on": [],
                "status": "pending",
            },
            {
                "task_id": "task_2",
                "description": "Search web for RAG adoption benchmarks",
                "tool": "web_search",
                "priority": 1,
                "depends_on": [],
                "status": "pending",
            },
            {
                "task_id": "task_3",
                "description": "Find citations on Semantic Scholar based on arXiv results",
                "tool": "semantic_scholar_search",
                "priority": 2,
                "depends_on": ["task_1", "task_2"],
                "status": "pending",
            },
        ],
    ).model_dump()


@pytest.mark.anyio
async def test_orchestrator_runs_concurrent_dag_and_generates_grounded_report(
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.INFO)
    registry = ToolRegistry()
    arxiv_tool = StubArxivTool(delay=0.05)
    web_tool = StubWebTool(delay=0.05, sibling=arxiv_tool)
    s2_tool = StubSemanticScholarTool()
    arxiv_tool.register(registry)
    web_tool.register(registry)
    s2_tool.register(registry)

    llm = MockStructuredLLM(_build_three_task_plan())
    orchestrator = AgentOrchestrator(llm, registry, retry_backoff_seconds=0.0)
    progress_log = []

    state = await orchestrator.start_research(
        "Compare RAG benchmarks",
        on_progress=lambda u: progress_log.append(u.status),
    )
    assert state.current_execution_status == "awaiting_approval"
    assert arxiv_tool.call_count == 0

    final_state = await orchestrator.approve_and_execute(
        state.research_id,
        background=False,
        on_progress=lambda u: progress_log.append(u.status),
    )

    assert final_state.current_execution_status == "completed"
    assert final_state.duration_ms is not None and final_state.duration_ms >= 0
    assert web_tool.saw_sibling_active is True
    assert s2_tool.call_count == 1
    assert len(final_state.sources) == 3
    assert all(rec.status == "completed" for rec in final_state.task_results.values())
    assert final_state.analysis is not None
    assert final_state.final_report is not None
    assert len(final_state.final_report.citations) == 3
    assert "http://arxiv.org/abs/2501.00001v1" in final_state.final_report.markdown
    assert "analyzing" in progress_log and "generating_report" in progress_log


@pytest.mark.anyio
async def test_orchestrator_retries_transient_errors_and_handles_failed_dependency():
    registry = ToolRegistry()
    # Fails 3 times (> max_task_retries=1) with transient timeout so task_1 fails cleanly.
    arxiv_tool = StubArxivTool(fail_times=5, error_msg="arXiv request timed out")
    web_tool = StubWebTool()
    s2_tool = StubSemanticScholarTool()
    arxiv_tool.register(registry)
    web_tool.register(registry)
    s2_tool.register(registry)

    plan = ResearchPlan(
        research_goal="Test failure isolation",
        complexity="medium",
        tasks=[
            {
                "task_id": "task_1",
                "description": "Unstable arXiv lookup",
                "tool": "arxiv_search",
                "priority": 1,
                "depends_on": [],
            },
            {
                "task_id": "task_2",
                "description": "Independent web lookup",
                "tool": "web_search",
                "priority": 1,
                "depends_on": [],
            },
            {
                "task_id": "task_3",
                "description": "Dependent S2 lookup",
                "tool": "semantic_scholar_search",
                "priority": 2,
                "depends_on": ["task_1"],
            },
        ],
    ).model_dump()

    orchestrator = AgentOrchestrator(
        MockStructuredLLM(plan),
        registry,
        max_task_retries=1,
        retry_backoff_seconds=0.0,
    )
    state = await orchestrator.start_research("Test failure isolation")
    final_state = await orchestrator.approve_and_execute(state.research_id, background=False)

    assert final_state.current_execution_status == "completed"
    assert final_state.task_results["task_1"].status == "failed"
    assert final_state.task_results["task_1"].attempts == 2
    assert final_state.task_results["task_2"].status == "completed"
    assert final_state.task_results["task_3"].status == "failed"
    assert s2_tool.call_count == 0
    assert len(final_state.sources) == 1
    assert len(final_state.errors) >= 2


@pytest.mark.anyio
async def test_orchestrator_recovers_after_transient_retry():
    registry = ToolRegistry()
    arxiv_tool = StubArxivTool(fail_times=2, error_msg="HTTP 429 rate limit")
    arxiv_tool.register(registry)

    plan = ResearchPlan(
        research_goal="Retry transient failure",
        complexity="simple",
        tasks=[
            {
                "task_id": "task_1",
                "description": "Search arXiv",
                "tool": "arxiv_search",
                "priority": 1,
                "depends_on": [],
            }
        ],
    ).model_dump()

    orchestrator = AgentOrchestrator(
        MockStructuredLLM(plan),
        registry,
        max_task_retries=2,
        retry_backoff_seconds=0.0,
    )
    state = await orchestrator.start_research("Retry transient failure")
    final_state = await orchestrator.approve_and_execute(state.research_id, background=False)

    assert final_state.current_execution_status == "completed"
    assert final_state.task_results["task_1"].attempts == 3
    assert final_state.task_results["task_1"].status == "completed"


@pytest.mark.anyio
async def test_orchestrator_enforces_tool_call_and_duplicate_guards():
    registry = ToolRegistry()
    arxiv_tool = StubArxivTool()
    arxiv_tool.register(registry)

    plan = ResearchPlan(
        research_goal="Budget limit check",
        complexity="medium",
        tasks=[
            {
                "task_id": "task_1",
                "description": "First search",
                "tool": "arxiv_search",
                "priority": 1,
                "depends_on": [],
            },
            {
                "task_id": "task_2",
                "description": "Second search",
                "tool": "arxiv_search",
                "priority": 2,
                "depends_on": ["task_1"],
            },
        ],
    ).model_dump()

    orchestrator = AgentOrchestrator(
        MockStructuredLLM(plan),
        registry,
        max_tool_calls=1,
        max_llm_iterations=4,
    )
    state = await orchestrator.start_research("Budget limit check")
    final_state = await orchestrator.approve_and_execute(state.research_id, background=False)

    assert final_state.total_tool_calls == 1
    assert final_state.task_results["task_1"].status == "completed"
    assert final_state.task_results["task_2"].status == "failed"
    assert "Tool call limit reached" in (final_state.task_results["task_2"].error or "")

    # Verify duplicate guard directly.
    executed_ids = {"task_1"}
    await orchestrator._execute_single_task(
        final_state,
        final_state.research_plan.tasks[0],
        executed_ids,
        None,
    )
    assert arxiv_tool.call_count == 1


@pytest.mark.anyio
async def test_orchestrator_cancellation_blocks_execution():
    registry = ToolRegistry()
    StubArxivTool().register(registry)
    plan = ResearchPlan(
        research_goal="Cancel me",
        complexity="simple",
        tasks=[
            {
                "task_id": "task_1",
                "description": "Search arXiv",
                "tool": "arxiv_search",
                "priority": 1,
                "depends_on": [],
            }
        ],
    ).model_dump()

    orchestrator = AgentOrchestrator(MockStructuredLLM(plan), registry)
    state = await orchestrator.start_research("Cancel me")
    cancelled = await orchestrator.cancel_research(state.research_id, note="Changed mind")

    assert cancelled.current_execution_status == "cancelled"
    assert cancelled.task_results["task_1"].status == "cancelled"

    with pytest.raises(ResearchRunStateError):
        await orchestrator.approve_and_execute(state.research_id)


def test_orchestrator_http_endpoints_and_sse_stream():
    registry = ToolRegistry()
    StubArxivTool().register(registry)
    StubWebTool().register(registry)
    StubSemanticScholarTool().register(registry)

    orchestrator = AgentOrchestrator(
        MockStructuredLLM(_build_three_task_plan()),
        registry,
        retry_backoff_seconds=0.0,
    )
    app.dependency_overrides[get_agent_orchestrator] = lambda: orchestrator

    try:
        client = TestClient(app)
        created = client.post("/api/research/runs", json={"question": "Compare RAG benchmarks"})
        assert created.status_code == 200
        run_id = created.json()["research_id"]
        assert created.json()["current_execution_status"] == "awaiting_approval"

        approved = client.post(
            f"/api/research/runs/{run_id}/approve",
            json={"background": False},
        )
        assert approved.status_code == 200
        assert approved.json()["current_execution_status"] == "completed"
        assert approved.json()["final_report"]["title"] == "RAG Architecture Synthesis"

        fetched = client.get(f"/api/research/runs/{run_id}")
        assert fetched.status_code == 200
        assert len(fetched.json()["progress_events"]) >= 4

        streamed = client.get(f"/api/research/runs/{run_id}/stream")
        assert streamed.status_code == 200
        assert "data: " in streamed.text
        assert '"completed"' in streamed.text

        listed = client.get("/api/research/runs")
        assert listed.status_code == 200
        assert any(r["research_id"] == run_id for r in listed.json())

        tools_resp = client.get("/api/research/tools")
        assert tools_resp.status_code == 200
        assert len(tools_resp.json()) >= 1

        # Create another run and edit its plan before approving.
        created2 = client.post("/api/research/runs", json={"question": "Editable plan test"})
        run_id_2 = created2.json()["research_id"]
        edited_plan = created2.json()["research_plan"]
        edited_plan["research_goal"] = "Updated research goal by user"
        edited_plan["tasks"][0]["description"] = "Edited arXiv query description"
        updated = client.patch(
            f"/api/research/runs/{run_id_2}/plan",
            json={"plan": edited_plan},
        )
        assert updated.status_code == 200
        assert updated.json()["research_plan"]["research_goal"] == "Updated research goal by user"
    finally:
        app.dependency_overrides.clear()


def test_canonical_research_api_endpoints():
    registry = ToolRegistry()
    StubArxivTool().register(registry)
    StubWebTool().register(registry)
    StubSemanticScholarTool().register(registry)

    orchestrator = AgentOrchestrator(
        MockStructuredLLM(_build_three_task_plan()),
        registry,
        retry_backoff_seconds=0.0,
    )
    app.dependency_overrides[get_agent_orchestrator] = lambda: orchestrator

    try:
        client = TestClient(app)

        # 1. POST /api/research
        created = client.post("/api/research", json={"question": "Compare RAG systems"})
        assert created.status_code == 200
        research_id = created.json()["research_id"]

        # 2. GET /api/research/{id}
        fetched = client.get(f"/api/research/{research_id}")
        assert fetched.status_code == 200
        assert fetched.json()["current_execution_status"] == "awaiting_approval"

        # 7 (early). GET /api/research/{id}/report returns 409 before completion
        early_report = client.get(f"/api/research/{research_id}/report")
        assert early_report.status_code == 409

        # 3. POST /api/research/{id}/approve
        approved = client.post(
            f"/api/research/{research_id}/approve",
            json={"background": False},
        )
        assert approved.status_code == 200
        assert approved.json()["current_execution_status"] == "completed"

        # 5. GET /api/research/{id}/progress
        progress = client.get(f"/api/research/{research_id}/progress")
        assert progress.status_code == 200
        assert progress.json()["progress_percent"] == 100.0
        assert progress.json()["completed_tasks"] == 3

        # 7. GET /api/research/{id}/report
        report = client.get(f"/api/research/{research_id}/report")
        assert report.status_code == 200
        assert report.json()["title"] == "RAG Architecture Synthesis"

        # 4. POST /api/research/{id}/cancel on an awaiting session
        created2 = client.post("/api/research", json={"question": "Cancel session check"})
        research_id_2 = created2.json()["research_id"]
        cancelled = client.post(f"/api/research/{research_id_2}/cancel", json={"note": "Abort"})
        assert cancelled.status_code == 200
        assert cancelled.json()["current_execution_status"] == "cancelled"

        # 6. GET /api/research/history
        history = client.get("/api/research/history")
        assert history.status_code == 200
        ids = {item["research_id"] for item in history.json()}
        assert {research_id, research_id_2}.issubset(ids)

        # SSE stream emits structured events, IDs, sources_added, and supports Last-Event-ID resume.
        sse_full = client.get(f"/api/research/{research_id}/stream")
        assert sse_full.status_code == 200
        assert "id: 1\n" in sse_full.text
        assert '"event": "agent_started"' in sse_full.text
        assert '"event": "tool_called"' in sse_full.text
        assert '"event": "task_completed"' in sse_full.text
        assert '"event": "report_generation_started"' in sse_full.text
        assert '"event": "research_completed"' in sse_full.text
        assert '"thinking"' not in sse_full.text

        total_events = len(progress.json()["progress_events"])
        sse_resumed = client.get(
            f"/api/research/{research_id}/stream",
            headers={"Last-Event-ID": str(total_events - 1)},
        )
        assert sse_resumed.status_code == 200
        assert f"id: {total_events}\n" in sse_resumed.text
        assert "id: 1\n" not in sse_resumed.text
    finally:
        app.dependency_overrides.clear()
