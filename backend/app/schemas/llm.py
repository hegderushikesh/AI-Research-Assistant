"""Pydantic schemas for local Ollama LLM requests and responses."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ChatMessage(BaseModel):
    """Single chat message passed to the Ollama /api/chat endpoint."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class LLMChatRequest(BaseModel):
    """Request payload for POST /api/llm/chat."""

    prompt: str | None = Field(default=None, min_length=1)
    messages: list[ChatMessage] | None = None
    system_prompt: str | None = None
    stream: bool = False
    use_tools: bool = False
    max_iterations: int | None = Field(default=None, ge=1, le=10)
    response_format: Literal["text", "json"] = "text"
    json_schema: dict[str, Any] | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    think: bool | None = None

    @model_validator(mode="after")
    def validate_prompt_or_messages(self) -> "LLMChatRequest":
        """Require either a prompt string or a non-empty messages list."""
        if not self.prompt and not self.messages:
            raise ValueError("Either 'prompt' or 'messages' must be provided.")
        if self.stream and (self.response_format == "json" or self.json_schema is not None):
            raise ValueError("Structured JSON output is only supported when stream=false.")
        if self.stream and self.use_tools:
            raise ValueError("Tool orchestration is only supported when stream=false.")
        return self


class LLMChatResponse(BaseModel):
    """Response payload for non-streaming chat requests."""

    model: str
    content: str
    thinking: str | None = None
    structured_output: dict[str, Any] | list[Any] | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    iterations: int = 1
    stopped_reason: str | None = None
    done_reason: str | None = None
    eval_count: int | None = None
    total_duration_ms: float | None = None


class ModelAvailabilityResponse(BaseModel):
    """Status of the local Ollama daemon and configured Qwen model."""

    reachable: bool
    available: bool
    model: str
    base_url: str
    installed_models: list[str] = Field(default_factory=list)
    error: str | None = None
