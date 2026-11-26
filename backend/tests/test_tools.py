"""Unit tests for the tool-calling framework, concrete tools, and orchestrator."""

import logging

import httpx
from pydantic import BaseModel, Field
import pytest

from app.services.llm_service import OllamaLLMService
from app.services.research_http import TTLCache
from app.services.tavily_service import TavilyService
from app.services.tool_orchestrator import ToolCallingOrchestrator
from app.tools import (
    ArxivTool,
    BaseTool,
    CrossrefTool,
    SemanticScholarTool,
    ToolCallRequest,
    ToolDefinition,
    ToolExecutionResult,
    ToolNotFoundError,
    ToolRegistry,
    WebSearchTool,
    create_default_tool_registry,
)

_REAL_ASYNC_CLIENT = httpx.AsyncClient


class EchoInput(BaseModel):
    text: str = Field(..., min_length=1)
    repeat: int = Field(default=1, ge=1, le=5)


class EchoTool(BaseTool):
    name = "echo_tool"
    description = "Echo text a specified number of times."
    input_schema = EchoInput

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[EchoInput] = []

    async def execute(self, params: EchoInput) -> dict[str, str]:
        self.calls.append(params)
        return {"output": params.text * params.repeat}


class UpperInput(BaseModel):
    value: str = Field(..., min_length=1)


class UpperTool(BaseTool):
    name = "upper_tool"
    description = "Convert text to uppercase."
    input_schema = UpperInput

    async def execute(self, params: UpperInput) -> dict[str, str]:
        return {"upper": params.value.upper()}


def _patch_httpx(monkeypatch: pytest.MonkeyPatch, target_module: str, handler) -> None:
    transport = httpx.MockTransport(handler)

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr(f"{target_module}.httpx.AsyncClient", factory)


def test_tool_self_registration_and_definitions():
    registry = ToolRegistry()
    echo = EchoTool().register(registry)

    assert registry.has_tool("echo_tool")
    assert registry.get_tool("echo_tool") is echo
    assert registry.list_tools() == ["echo_tool"]

    with pytest.raises(ValueError):
        EchoTool().register(registry)

    definitions = registry.get_tool_definitions()
    assert len(definitions) == 1
    assert isinstance(definitions[0], ToolDefinition)
    assert definitions[0].name == "echo_tool"
    assert "text" in definitions[0].parameters["properties"]

    with pytest.raises(ToolNotFoundError):
        registry.get_tool("missing")


def test_default_registry_contains_all_research_tools():
    registry = create_default_tool_registry()
    assert set(registry.list_tools()) == {
        "web_search",
        "arxiv_search",
        "openalex_search",
        "crossref_search",
        "pubmed_search",
    }


@pytest.mark.anyio
async def test_registry_executes_valid_tool_and_logs_invocation(
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.INFO)
    registry = ToolRegistry()
    echo = EchoTool().register(registry)

    result = await registry.execute_tool("echo_tool", '{"text": "ai ", "repeat": 2}')

    assert result.success is True
    assert result.data == {"output": "ai ai "}
    assert len(echo.calls) == 1
    assert any("Tool invocation started: tool=echo_tool" in rec.message for rec in caplog.records)
    assert any("Tool invocation succeeded: tool=echo_tool" in rec.message for rec in caplog.records)


@pytest.mark.anyio
async def test_registry_rejects_unregistered_and_malformed_arguments():
    registry = ToolRegistry()
    echo = EchoTool().register(registry)

    missing_res = await registry.execute_tool("unknown_tool", {"text": "hi"})
    assert missing_res.success is False
    assert "not registered" in missing_res.error

    malformed_json = await registry.execute_tool("echo_tool", "{not valid json")
    assert malformed_json.success is False
    assert "Malformed JSON" in malformed_json.error

    invalid_schema = await registry.execute_tool("echo_tool", {"text": "", "repeat": 99})
    assert invalid_schema.success is False
    assert "Invalid arguments" in invalid_schema.error
    assert echo.calls == []


@pytest.mark.anyio
async def test_arxiv_tool_parses_atom_xml(monkeypatch: pytest.MonkeyPatch):
    xml_payload = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.00001v1</id>
        <published>2024-01-01T00:00:00Z</published>
        <title>Sample RAG Paper</title>
        <summary>Retrieval augmented generation study.</summary>
        <author><name>Alice Researcher</name></author>
        <link title="pdf" href="http://arxiv.org/pdf/2401.00001v1" />
      </entry>
    </feed>"""

    def handler(request: httpx.Request) -> httpx.Response:
        assert "export.arxiv.org" in str(request.url)
        return httpx.Response(200, text=xml_payload)

    _patch_httpx(monkeypatch, "app.services.research_http", handler)
    from app.services.arxiv_service import ArxivService

    registry = ToolRegistry()
    ArxivTool(
        service=ArxivService(min_interval_seconds=0.0, cache=TTLCache(ttl_seconds=0))
    ).register(registry)

    res = await registry.execute_tool("arxiv_search", {"query": "RAG", "max_results": 1})
    assert res.success is True
    assert res.data["provider"] == "arxiv"
    assert res.data["total_results"] == 1
    assert res.data["sources"][0]["title"] == "Sample RAG Paper"
    assert res.data["sources"][0]["authors"] == ["Alice Researcher"]


@pytest.mark.anyio
async def test_web_semantic_scholar_and_crossref_tools(monkeypatch: pytest.MonkeyPatch):
    def tavily_handler(request: httpx.Request) -> httpx.Response:
        assert "api.tavily.com" in str(request.url)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "FastAPI Docs",
                        "url": "https://fastapi.tiangolo.com/",
                        "content": "FastAPI web framework documentation.",
                        "published_date": "2025-01-10",
                        "score": 0.95,
                    }
                ]
            },
        )

    _patch_httpx(monkeypatch, "app.services.research_http", tavily_handler)
    tavily_service = TavilyService(
        api_key="tvly-test-key",
        cache=TTLCache(ttl_seconds=0),
        circuit_state={},
    )
    web_res = await WebSearchTool(service=tavily_service).run({"query": "FastAPI", "max_results": 2})
    assert web_res.success is True
    assert web_res.data["provider"] == "tavily"
    assert web_res.data["sources"][0]["title"] == "FastAPI Docs"
    assert web_res.data["sources"][0]["url"] == "https://fastapi.tiangolo.com/"

    def s2_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "total": 1,
                "data": [
                    {
                        "paperId": "p1",
                        "title": "Attention Is All You Need",
                        "authors": [{"name": "Ashish Vaswani"}],
                        "year": 2017,
                        "citationCount": 100000,
                        "venue": "NeurIPS",
                        "url": "https://www.semanticscholar.org/paper/p1",
                    }
                ],
            },
        )

    _patch_httpx(monkeypatch, "app.services.research_http", s2_handler)
    from app.services.semantic_scholar_service import SemanticScholarService

    s2_res = await SemanticScholarTool(
        service=SemanticScholarService(cache=TTLCache(ttl_seconds=0))
    ).run({"query": "Attention", "limit": 1})
    assert s2_res.success is True
    assert s2_res.data["sources"][0]["citation_count"] == 100000

    def crossref_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/works/10.1000/xyz")
        return httpx.Response(
            200,
            json={
                "message": {
                    "DOI": "10.1000/xyz",
                    "title": ["Journal Study"],
                    "container-title": ["Nature"],
                    "author": [{"given": "Ada", "family": "Lovelace"}],
                    "published": {"date-parts": [[2024]]},
                    "URL": "https://doi.org/10.1000/xyz",
                }
            },
        )

    _patch_httpx(monkeypatch, "app.services.research_http", crossref_handler)
    from app.services.crossref_service import CrossrefService

    cr_res = await CrossrefTool(
        service=CrossrefService(cache=TTLCache(ttl_seconds=0))
    ).run({"doi": "10.1000/xyz"})
    assert cr_res.success is True
    assert cr_res.data["sources"][0]["authors"] == ["Ada Lovelace"]
    assert cr_res.data["sources"][0]["url"] == "https://doi.org/10.1000/xyz"


class FakeToolCapableLLM:
    """Model-independent fake LLM client for testing orchestrator loops."""

    def __init__(self, turns: list[dict]) -> None:
        self._turns = list(turns)
        self.received_messages: list[list[dict]] = []
        self.received_tools: list[list[ToolDefinition]] = []

    async def generate_with_tools(
        self,
        *,
        messages,
        tools,
        temperature=None,
        think=None,
    ):
        self.received_messages.append(list(messages))
        self.received_tools.append(list(tools))
        return self._turns.pop(0)

    def format_assistant_tool_message(self, turn_response):
        return {
            "role": "assistant",
            "content": turn_response.get("content", ""),
            "tool_calls": [c.model_dump() for c in turn_response.get("tool_calls", [])],
        }

    def format_tool_result_message(self, tool_call: ToolCallRequest, result: ToolExecutionResult):
        return {
            "role": "tool",
            "tool_name": tool_call.name,
            "content": result.model_dump_json(),
        }


@pytest.mark.anyio
async def test_orchestrator_runs_sequential_tool_calls_and_recovers_from_invalid_tool():
    registry = ToolRegistry()
    EchoTool().register(registry)
    UpperTool().register(registry)

    fake_llm = FakeToolCapableLLM(
        turns=[
            {
                "model": "fake-llm",
                "content": "",
                "tool_calls": [
                    ToolCallRequest(id="1", name="not_registered", arguments={}),
                    ToolCallRequest(id="2", name="echo_tool", arguments={"text": "hello", "repeat": 2}),
                ],
            },
            {
                "model": "fake-llm",
                "content": "",
                "tool_calls": [
                    ToolCallRequest(id="3", name="upper_tool", arguments={"value": "hellohello"}),
                ],
            },
            {
                "model": "fake-llm",
                "content": "Final result: HELLOHELLO",
                "tool_calls": [],
            },
        ]
    )

    orchestrator = ToolCallingOrchestrator(fake_llm, registry, max_iterations=5)
    result = await orchestrator.run("Echo hello twice and uppercase it.")

    assert result["stopped_reason"] == "completed"
    assert result["iterations"] == 3
    assert result["content"] == "Final result: HELLOHELLO"
    assert len(result["tool_calls"]) == 3
    assert result["tool_calls"][0]["success"] is False
    assert result["tool_calls"][1]["tool_name"] == "echo_tool"
    assert result["tool_calls"][1]["success"] is True
    assert result["tool_calls"][2]["tool_name"] == "upper_tool"
    assert result["tool_calls"][2]["data"] == {"upper": "HELLOHELLO"}
    assert len(fake_llm.received_tools[0]) == 2


@pytest.mark.anyio
async def test_orchestrator_enforces_max_iterations_limit():
    registry = ToolRegistry()
    EchoTool().register(registry)

    infinite_turns = [
        {
            "model": "fake-llm",
            "content": "",
            "tool_calls": [ToolCallRequest(id=str(i), name="echo_tool", arguments={"text": "loop"})],
        }
        for i in range(5)
    ]
    fake_llm = FakeToolCapableLLM(turns=infinite_turns)

    orchestrator = ToolCallingOrchestrator(fake_llm, registry, max_iterations=2)
    result = await orchestrator.run("Loop forever")

    assert result["stopped_reason"] == "max_iterations"
    assert result["iterations"] == 2
    assert len(result["tool_calls"]) == 2


def test_ollama_service_parses_native_and_json_fallback_tool_calls():
    native_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "function": {"name": "arxiv_search", "arguments": {"query": "llm"}}}
        ],
    }
    parsed = OllamaLLMService._parse_tool_calls(native_msg)
    assert len(parsed) == 1
    assert parsed[0].name == "arxiv_search"
    assert parsed[0].arguments == {"query": "llm"}

    fallback_msg = {
        "role": "assistant",
        "content": '{"tool_name": "crossref_search", "arguments": {"doi": "10.1000/1"}}',
    }
    parsed_fallback = OllamaLLMService._parse_tool_calls(fallback_msg)
    assert len(parsed_fallback) == 1
    assert parsed_fallback[0].name == "crossref_search"
