"""LLM test endpoints backed by local Ollama inference."""

import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.core.config import Settings, get_settings
from app.schemas.llm import (
    LLMChatRequest,
    LLMChatResponse,
    ModelAvailabilityResponse,
)
from app.services.llm_service import (
    LLMServiceError,
    OllamaLLMService,
    get_llm_service,
)
from app.services.tool_orchestrator import ToolCallingOrchestrator
from app.tools import ToolRegistry, create_default_tool_registry

router = APIRouter(prefix="/llm", tags=["LLM"])


def get_tool_registry() -> ToolRegistry:
    """Provide the configured default ToolRegistry."""
    return create_default_tool_registry()


def _raise_http_error(exc: LLMServiceError) -> None:
    """Convert an LLMServiceError into a structured HTTPException."""
    raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.get(
    "/status",
    response_model=ModelAvailabilityResponse,
    summary="Check local Ollama and configured model availability",
)
async def llm_status(
    llm_service: OllamaLLMService = Depends(get_llm_service),
) -> ModelAvailabilityResponse:
    """Verify connectivity to Ollama and presence of the configured model."""
    status = await llm_service.check_model_availability()
    return ModelAvailabilityResponse(**status)


@router.post(
    "/chat",
    response_model=LLMChatResponse,
    summary="Run local chat inference with the configured Ollama Qwen model",
)
async def llm_chat(
    request: LLMChatRequest,
    llm_service: OllamaLLMService = Depends(get_llm_service),
    registry: ToolRegistry = Depends(get_tool_registry),
    settings: Settings = Depends(get_settings),
):
    """Execute standard, structured JSON, tool-calling, or streaming chat via Ollama."""
    messages_payload = (
        [msg.model_dump() for msg in request.messages]
        if request.messages is not None
        else None
    )

    if request.stream:
        stream_iter = llm_service.stream_response(
            prompt=request.prompt,
            messages=messages_payload,
            system_prompt=request.system_prompt,
            temperature=request.temperature,
            think=request.think,
        )
        try:
            first_chunk = await anext(stream_iter)
        except StopAsyncIteration:
            first_chunk = None
        except LLMServiceError as exc:
            _raise_http_error(exc)

        async def event_stream():
            try:
                if first_chunk is not None:
                    yield f"data: {json.dumps(first_chunk)}\n\n"
                async for chunk in stream_iter:
                    yield f"data: {json.dumps(chunk)}\n\n"
            except LLMServiceError as exc:
                yield f"event: error\ndata: {json.dumps({'detail': exc.message})}\n\n"
            finally:
                await stream_iter.aclose()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    try:
        if request.use_tools:
            orchestrator = ToolCallingOrchestrator(
                llm_client=llm_service,
                registry=registry,
                max_iterations=request.max_iterations or settings.ollama_max_tool_iterations,
            )
            result = await orchestrator.run(
                prompt=request.prompt,
                messages=messages_payload,
                system_prompt=request.system_prompt,
                temperature=request.temperature,
                think=request.think,
            )
        elif request.response_format == "json" or request.json_schema is not None:
            result = await llm_service.generate_structured_response(
                prompt=request.prompt,
                response_schema=request.json_schema,
                messages=messages_payload,
                system_prompt=request.system_prompt,
                temperature=request.temperature,
                think=request.think,
            )
        else:
            result = await llm_service.generate_response(
                prompt=request.prompt,
                messages=messages_payload,
                system_prompt=request.system_prompt,
                temperature=request.temperature,
                think=request.think,
            )
    except LLMServiceError as exc:
        _raise_http_error(exc)

    return LLMChatResponse(**result)
