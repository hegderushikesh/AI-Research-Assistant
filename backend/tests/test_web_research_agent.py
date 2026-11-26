"""Unit tests for WebResearchAgent."""

import json

from pydantic import BaseModel, Field
import pytest

from app.agents.web_research_agent import WebResearchAgent
from app.schemas.plan import ResearchTask
from app.schemas.research import ResearchSearchResult, ResearchSource
from app.tools import BaseTool, ToolRegistry


class _WebIn(BaseModel):
    query: str = Field(..., min_length=1)


class _StubWebSearchTool(BaseTool):
    name = "web_search"
    description = "Stub web search"
    input_schema = _WebIn

    def __init__(self, sources: list[ResearchSource]) -> None:
        super().__init__()
        self._sources = sources
        self.calls: list[str] = []

    async def execute(self, params: _WebIn) -> dict:
        self.calls.append(params.query)
        return ResearchSearchResult(
            provider="tavily",
            query=params.query,
            total_results=len(self._sources),
            sources=self._sources,
        ).model_dump()


class _MockWebLLM:
    def __init__(self, findings_payload: dict) -> None:
        self._findings_payload = findings_payload

    async def generate_structured_response(self, *, response_schema, **kwargs) -> dict:
        name = response_schema.__name__ if isinstance(response_schema, type) else "dict"
        if name == "_WebFindingsDraft":
            payload = self._findings_payload
        else:
            payload = {"query": "FastAPI async benchmark"}
        return {
            "model": "mock-qwen3:1.7b",
            "content": json.dumps(payload),
            "structured_output": payload,
        }


@pytest.mark.anyio
async def test_web_research_agent_deduplicates_preserves_urls_and_rejects_fabricated_urls():
    duplicate_sources = [
        ResearchSource(
            source_type="web",
            title="FastAPI Official",
            url="https://fastapi.tiangolo.com/async/",
            snippet="FastAPI supports async def endpoints natively.",
            published_date="2025-01-10",
        ),
        ResearchSource(
            source_type="web",
            title="FastAPI Official Duplicate",
            url="https://fastapi.tiangolo.com/async",
            snippet="Duplicate trailing slash variant.",
            published_date="2025-01-10",
        ),
        ResearchSource(
            source_type="web",
            title="Uvicorn Docs",
            url="https://www.uvicorn.org/",
            snippet="Uvicorn is an ASGI web server implementation.",
            published_date="2024-11-05",
        ),
    ]
    registry = ToolRegistry()
    web_tool = _StubWebSearchTool(duplicate_sources).register(registry)

    llm = _MockWebLLM(
        {
            "findings": [
                {
                    "claim": "FastAPI supports async endpoints natively.",
                    "source_url": "https://fastapi.tiangolo.com/async/",
                },
                {
                    "claim": "Fabricated claim from nonexistent URL.",
                    "source_url": "https://fake-invented-site.example/",
                },
            ]
        }
    )
    agent = WebResearchAgent(llm, registry)
    task = ResearchTask(
        task_id="task_1",
        description="Search web for FastAPI async capabilities",
        tool="web_search",
        priority=1,
    )

    args, llm_arg_calls = await agent.prepare_arguments(
        task=task,
        original_question="How does FastAPI handle async?",
        dependency_context={},
        use_llm=True,
    )
    tool_res = await agent.execute_task(task, args)
    structured, llm_extract_calls = await agent.process_task_result(
        task=task,
        arguments=args,
        raw_output=tool_res.data,
        use_llm=True,
    )

    assert llm_arg_calls == 1
    assert llm_extract_calls == 1
    assert len(web_tool.calls) == 1
    assert structured.duplicates_removed == 1
    assert len(structured.sources) == 2
    assert structured.sources[0].url == "https://fastapi.tiangolo.com/async/"
    assert len(structured.findings) == 1
    assert structured.findings[0].source_url == "https://fastapi.tiangolo.com/async/"


@pytest.mark.anyio
async def test_web_research_agent_deterministic_fallback_without_llm():
    sources = [
        ResearchSource(
            source_type="web",
            title="Python Docs",
            url="https://docs.python.org/3/library/asyncio.html",
            snippet="asyncio is a library to write concurrent code.",
        )
    ]
    registry = ToolRegistry()
    _StubWebSearchTool(sources).register(registry)

    agent = WebResearchAgent(_MockWebLLM({}), registry)
    task = ResearchTask(
        task_id="task_1",
        description="asyncio docs",
        tool="web_search",
        priority=1,
    )

    args, calls = await agent.prepare_arguments(
        task=task,
        original_question="What is asyncio?",
        dependency_context={},
        use_llm=False,
    )
    res = await agent.execute_task(task, args)
    structured, extract_calls = await agent.process_task_result(
        task=task,
        arguments=args,
        raw_output=res.data,
        use_llm=False,
    )

    assert calls == 0
    assert extract_calls == 0
    assert len(structured.findings) == 1
    assert structured.findings[0].source_url == "https://docs.python.org/3/library/asyncio.html"

