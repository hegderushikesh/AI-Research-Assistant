"""Schemas for health-check responses."""

from pydantic import BaseModel


class LLMConfigStatus(BaseModel):
    """Configured local LLM metadata."""

    provider: str
    base_url: str
    model: str


class HealthResponse(BaseModel):
    """Standardized API health-check payload."""

    status: str
    app_name: str
    version: str
    environment: str
    database: str
    llm: LLMConfigStatus
