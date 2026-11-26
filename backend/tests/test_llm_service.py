"""Unit tests for OllamaLLMService and /api/llm/* endpoints."""

import json

from fastapi.testclient import TestClient
import httpx
from pydantic import BaseModel
import pytest

from app.main import app
from app.services.llm_service import (
    LLMConnectionError,
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    OllamaLLMService,
    get_llm_service,
)


class ResearchSummary(BaseModel):
    topic: str
    ready: bool


_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _patch_async_client(monkeypatch: pytest.MonkeyPatch, handler):
    """Replace httpx.AsyncClient in llm_service with a MockTransport-backed client."""
    transport = httpx.MockTransport(handler)

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr("app.services.llm_service.httpx.AsyncClient", factory)


@pytest.mark.anyio
async def test_check_model_availability_found(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "test-qwen:1.7b"}]})

    _patch_async_client(monkeypatch, handler)
    service = OllamaLLMService(base_url="http://mock-ollama:11434", model="test-qwen:1.7b")
    status = await service.check_model_availability()

    assert status["reachable"] is True
    assert status["available"] is True
    assert status["model"] == "test-qwen:1.7b"


@pytest.mark.anyio
async def test_check_model_availability_handles_connection_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    _patch_async_client(monkeypatch, handler)
    service = OllamaLLMService(base_url="http://mock-ollama:11434", model="test-qwen:1.7b")
    status = await service.check_model_availability()

    assert status["reachable"] is False
    assert status["available"] is False
    assert "Could not connect to Ollama" in status["error"]


@pytest.mark.anyio
async def test_generate_response_success(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "test-qwen:1.7b"
        assert body["stream"] is False
        return httpx.Response(
            200,
            json={
                "model": "test-qwen:1.7b",
                "message": {"role": "assistant", "content": "Hello from local Qwen."},
                "done_reason": "stop",
                "eval_count": 12,
                "total_duration": 250_000_000,
            },
        )

    _patch_async_client(monkeypatch, handler)
    service = OllamaLLMService(base_url="http://mock-ollama:11434", model="test-qwen:1.7b")
    result = await service.generate_response("Say hello")

    assert result["content"] == "Hello from local Qwen."
    assert result["eval_count"] == 12
    assert result["total_duration_ms"] == 250.0


@pytest.mark.anyio
async def test_generate_structured_response_with_pydantic_schema(
    monkeypatch: pytest.MonkeyPatch,
):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert isinstance(body["format"], dict)
        assert "properties" in body["format"]
        return httpx.Response(
            200,
            json={
                "model": "test-qwen:1.7b",
                "message": {
                    "role": "assistant",
                    "content": '{"topic": "transformers", "ready": true}',
                },
                "done_reason": "stop",
            },
        )

    _patch_async_client(monkeypatch, handler)
    service = OllamaLLMService(base_url="http://mock-ollama:11434", model="test-qwen:1.7b")
    result = await service.generate_structured_response(
        "Summarize",
        response_schema=ResearchSummary,
    )

    assert result["structured_output"] == {"topic": "transformers", "ready": True}


@pytest.mark.anyio
async def test_generate_structured_response_rejects_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
):
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "test-qwen:1.7b",
                "message": {"role": "assistant", "content": "not json"},
            },
        )

    _patch_async_client(monkeypatch, handler)
    service = OllamaLLMService(base_url="http://mock-ollama:11434", model="test-qwen:1.7b")

    with pytest.raises(LLMResponseError):
        await service.generate_structured_response("Return json")


@pytest.mark.anyio
async def test_generate_response_maps_connection_timeout_and_missing_model(
    monkeypatch: pytest.MonkeyPatch,
):
    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    _patch_async_client(monkeypatch, connect_handler)
    service = OllamaLLMService(base_url="http://mock-ollama:11434", model="test-qwen:1.7b")
    with pytest.raises(LLMConnectionError):
        await service.generate_response("Hello")

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    _patch_async_client(monkeypatch, timeout_handler)
    with pytest.raises(LLMTimeoutError):
        await service.generate_response("Hello")

    def not_found_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'test-qwen:1.7b' not found"})

    _patch_async_client(monkeypatch, not_found_handler)
    with pytest.raises(LLMModelNotFoundError):
        await service.generate_response("Hello")


@pytest.mark.anyio
async def test_stream_response_yields_chunks(monkeypatch: pytest.MonkeyPatch):
    ndjson = (
        '{"model":"test-qwen:1.7b","message":{"role":"assistant","content":"Hi "},"done":false}\n'
        '{"model":"test-qwen:1.7b","message":{"role":"assistant","content":"there"},"done":true,"done_reason":"stop"}\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        return httpx.Response(200, content=ndjson.encode("utf-8"))

    _patch_async_client(monkeypatch, handler)
    service = OllamaLLMService(base_url="http://mock-ollama:11434", model="test-qwen:1.7b")
    chunks = [chunk async for chunk in service.stream_response("Hi")]

    assert [c["content"] for c in chunks] == ["Hi ", "there"]
    assert chunks[-1]["done"] is True


def test_llm_chat_endpoint_returns_503_on_connection_error(
    monkeypatch: pytest.MonkeyPatch,
):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    _patch_async_client(monkeypatch, handler)
    app.dependency_overrides[get_llm_service] = lambda: OllamaLLMService(
        base_url="http://mock-ollama:11434",
        model="test-qwen:1.7b",
    )
    try:
        client = TestClient(app)
        response = client.post("/api/llm/chat", json={"prompt": "Hello"})
        assert response.status_code == 503
        assert "Failed to connect to Ollama" in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_llm_service_rejects_empty_config():
    with pytest.raises(ValueError):
        OllamaLLMService(base_url="", model="test-qwen:1.7b")
    with pytest.raises(ValueError):
        OllamaLLMService(base_url="http://mock-ollama:11434", model="")
