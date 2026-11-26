"""Unit tests for PlanningAgent and plan review/approval/cancellation APIs."""

import json

from fastapi.testclient import TestClient
import pytest

from app.agents.planning_agent import (
    PlanningAgent,
    PlanStateError,
    PlanValidationError,
)
from app.api.plans import get_planning_agent
from app.main import app
from app.schemas.plan import ResearchPlan, ResearchTask
from app.tools import ToolRegistry, create_default_tool_registry


class SpyLLMService:
    """Fake LLM service returning pre-canned structured ResearchPlan responses."""

    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    async def generate_structured_response(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        payload = self._responses.pop(0)
        return {
            "model": "mock-qwen3:1.7b",
            "content": json.dumps(payload),
            "structured_output": payload,
        }


def _make_agent(responses: list[dict], max_tasks: int = 6) -> tuple[PlanningAgent, SpyLLMService, ToolRegistry]:
    llm = SpyLLMService(responses)
    registry = create_default_tool_registry()
    agent = PlanningAgent(llm, registry, max_tasks=max_tasks)
    return agent, llm, registry


@pytest.mark.anyio
async def test_planning_simple_research_question_does_not_execute_tools(
    monkeypatch: pytest.MonkeyPatch,
):
    async def fail_if_executed(*args, **kwargs):
        raise AssertionError("Tools must not be executed during planning phase")

    monkeypatch.setattr(ToolRegistry, "execute_tool", fail_if_executed)

    canned = {
        "research_goal": "Look up DOI metadata for Attention Is All You Need.",
        "complexity": "simple",
        "tasks": [
            {
                "task_id": "task_1",
                "description": "Search Crossref for 'Attention Is All You Need' DOI and venue.",
                "tool": "crossref_search",
                "priority": 1,
                "depends_on": [],
                "status": "pending",
            }
        ],
    }
    agent, llm, _ = _make_agent([canned])
    plan = await agent.create_plan("What is the DOI of Attention Is All You Need?")

    assert plan.complexity == "simple"
    assert len(plan.tasks) == 1
    assert plan.tasks[0].tool == "crossref_search"
    assert plan.tasks[0].status == "pending"
    assert len(llm.calls) == 1


@pytest.mark.anyio
async def test_planning_complex_research_question_with_dependencies():
    canned = {
        "research_goal": "Synthesize RAG advancements across preprints, citations, and industry blogs.",
        "complexity": "complex",
        "tasks": [
            {
                "task_id": "task_1",
                "description": "Search arXiv for recent Retrieval-Augmented Generation preprints.",
                "tool": "arxiv_search",
                "priority": 1,
                "depends_on": [],
                "status": "pending",
            },
            {
                "task_id": "task_2",
                "description": "Search Semantic Scholar for citation impact of key RAG papers.",
                "tool": "semantic_scholar_search",
                "priority": 2,
                "depends_on": ["task_1"],
                "status": "pending",
            },
            {
                "task_id": "task_3",
                "description": "Search the web via Tavily for production RAG deployment benchmarks.",
                "tool": "web_search",
                "priority": 2,
                "depends_on": [],
                "status": "pending",
            },
            {
                "task_id": "task_4",
                "description": "Verify DOIs and publisher metadata for cited journal articles.",
                "tool": "crossref_search",
                "priority": 3,
                "depends_on": ["task_2"],
                "status": "pending",
            },
        ],
    }
    agent, _, _ = _make_agent([canned], max_tasks=6)
    plan = await agent.create_plan(
        "Compare recent Retrieval-Augmented Generation benchmarks across arXiv, peer-reviewed citations, and industry adoption."
    )

    assert plan.complexity == "complex"
    assert len(plan.tasks) == 4
    assert plan.tasks[1].depends_on == ["task_1"]
    assert plan.tasks[3].depends_on == ["task_2"]


@pytest.mark.anyio
async def test_rejects_unknown_or_code_execution_tool():
    unsafe_plan = {
        "research_goal": "Run arbitrary python code",
        "complexity": "simple",
        "tasks": [
            {
                "task_id": "task_1",
                "description": "Execute python script to scrape site",
                "tool": "python_exec",
                "priority": 1,
                "depends_on": [],
                "status": "pending",
            }
        ],
    }
    agent, _, _ = _make_agent([unsafe_plan, unsafe_plan])
    with pytest.raises(PlanValidationError, match="Unknown or unregistered tool"):
        await agent.create_plan("Scrape data using Python", max_repair_attempts=1)


def test_rejects_duplicate_tasks_task_limit_and_cycles():
    agent, _, _ = _make_agent([], max_tasks=2)

    dup_plan = ResearchPlan(
        research_goal="Compare transformers",
        complexity="medium",
        tasks=[
            ResearchTask(
                task_id="task_1",
                description="Search arXiv for transformer efficiency papers",
                tool="arxiv_search",
                priority=1,
            ),
            ResearchTask(
                task_id="task_2",
                description="Search arXiv for transformer efficiency papers.",
                tool="arxiv_search",
                priority=2,
            ),
        ],
    )
    with pytest.raises(PlanValidationError, match="Duplicate or redundant task"):
        agent.validate_plan(dup_plan)

    too_many = ResearchPlan(
        research_goal="Too many tasks",
        complexity="complex",
        tasks=[
            ResearchTask(task_id="task_1", description="Task A", tool="web_search", priority=1),
            ResearchTask(task_id="task_2", description="Task B", tool="arxiv_search", priority=2),
            ResearchTask(
                task_id="task_3", description="Task C", tool="crossref_search", priority=3
            ),
        ],
    )
    with pytest.raises(PlanValidationError, match="exceeding max_tasks=2"):
        agent.validate_plan(too_many)

    cyclic = ResearchPlan(
        research_goal="Cyclic deps",
        complexity="medium",
        tasks=[
            ResearchTask(
                task_id="task_1",
                description="Search web for topic",
                tool="web_search",
                priority=1,
                depends_on=["task_2"],
            ),
            ResearchTask(
                task_id="task_2",
                description="Search arXiv for topic",
                tool="arxiv_search",
                priority=2,
                depends_on=["task_1"],
            ),
        ],
    )
    with pytest.raises(PlanValidationError, match="Circular dependency"):
        agent.validate_plan(cyclic)


@pytest.mark.anyio
async def test_repairs_invalid_plan_on_retry():
    bad_first = {
        "research_goal": "Check paper",
        "complexity": "simple",
        "tasks": [
            {
                "task_id": "task_1",
                "description": "Search papers",
                "tool": "google_scholar",
                "priority": 1,
                "depends_on": [],
                "status": "pending",
            }
        ],
    }
    fixed_second = {
        "research_goal": "Check paper",
        "complexity": "simple",
        "tasks": [
            {
                "task_id": "task_1",
                "description": "Search Semantic Scholar for paper citations",
                "tool": "semantic_scholar_search",
                "priority": 1,
                "depends_on": [],
                "status": "pending",
            }
        ],
    }
    agent, llm, _ = _make_agent([bad_first, fixed_second])
    plan = await agent.create_plan("Find citations for GraphRAG")

    assert len(llm.calls) == 2
    assert plan.tasks[0].tool == "semantic_scholar_search"


def test_plan_review_approve_and_cancel_endpoints():
    canned = {
        "research_goal": "Investigate Qwen3 quantization trade-offs.",
        "complexity": "medium",
        "tasks": [
            {
                "task_id": "task_1",
                "description": "Search arXiv for LLM quantization benchmarks.",
                "tool": "arxiv_search",
                "priority": 1,
                "depends_on": [],
                "status": "pending",
            },
            {
                "task_id": "task_2",
                "description": "Search the web for Qwen3 GGUF performance reports.",
                "tool": "web_search",
                "priority": 2,
                "depends_on": ["task_1"],
                "status": "pending",
            },
        ],
    }
    store = {}
    agent = PlanningAgent(
        SpyLLMService([canned, canned]),
        create_default_tool_registry(),
        max_tasks=6,
        store=store,
    )
    app.dependency_overrides[get_planning_agent] = lambda: agent

    try:
        client = TestClient(app)

        created = client.post("/api/plans", json={"question": "How does Qwen3 quantization perform?"})
        assert created.status_code == 200
        body = created.json()
        plan_id = body["plan_id"]
        assert body["approval_status"] == "pending_review"
        assert body["plan"]["tasks"][0]["status"] == "pending"

        fetched = client.get(f"/api/plans/{plan_id}")
        assert fetched.status_code == 200

        approved = client.post(f"/api/plans/{plan_id}/approve", json={"note": "Looks good"})
        assert approved.status_code == 200
        assert approved.json()["approval_status"] == "approved"
        assert approved.json()["plan"]["tasks"][0]["status"] == "approved"

        # Create a second plan and cancel it, then verify approving a cancelled plan fails with 409.
        created2 = client.post("/api/plans", json={"question": "Another question"})
        plan_id_2 = created2.json()["plan_id"]
        cancelled = client.post(f"/api/plans/{plan_id_2}/cancel", json={"note": "User aborted"})
        assert cancelled.status_code == 200
        assert cancelled.json()["approval_status"] == "cancelled"
        assert cancelled.json()["plan"]["tasks"][0]["status"] == "cancelled"

        approve_after_cancel = client.post(f"/api/plans/{plan_id_2}/approve")
        assert approve_after_cancel.status_code == 409
    finally:
        app.dependency_overrides.clear()


@pytest.mark.anyio
async def test_agent_cancel_prevents_approval():
    canned = {
        "research_goal": "Test cancellation",
        "complexity": "simple",
        "tasks": [
            {
                "task_id": "task_1",
                "description": "Search arXiv for test topic",
                "tool": "arxiv_search",
                "priority": 1,
                "depends_on": [],
                "status": "pending",
            }
        ],
    }
    agent, _, _ = _make_agent([canned])
    record = await agent.create_for_review("Test topic")
    cancelled = agent.cancel_plan(record.plan_id, note="Not needed")
    assert cancelled.approval_status == "cancelled"

    with pytest.raises(PlanStateError):
        agent.approve_plan(record.plan_id)
