"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed application settings backed by environment variables and .env."""

    app_name: str = "AI Research Assistant API"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = True

    host: str = "0.0.0.0"
    port: int = 8000

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    database_url: str = "sqlite:///./research_assistant.db"

    ollama_base_url: str
    ollama_model: str
    ollama_timeout_seconds: float = 120.0
    ollama_connect_timeout_seconds: float = 5.0
    ollama_max_tool_iterations: int = 5

    tavily_api_key: str | None = None
    openalex_api_key: str | None = None
    pubmed_email: str | None = None
    semantic_scholar_api_key: str | None = None
    crossref_mailto: str | None = None
    arxiv_min_interval_seconds: float = 3.0
    research_api_timeout_seconds: float = 15.0
    research_api_max_retries: int = 2
    research_cache_ttl_seconds: int = 300
    research_cache_max_size: int = 128

    planning_max_tasks: int = 6

    orchestrator_max_tool_calls: int = 12
    orchestrator_max_llm_iterations: int = 12
    orchestrator_max_task_retries: int = 2

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_base_url(cls, value: str) -> str:
        """Normalize and ensure OLLAMA_BASE_URL is configured."""
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            raise ValueError("OLLAMA_BASE_URL must not be empty")
        return cleaned

    @field_validator("ollama_model")
    @classmethod
    def validate_ollama_model(cls, value: str) -> str:
        """Ensure OLLAMA_MODEL is configured."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("OLLAMA_MODEL must not be empty")
        return cleaned

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
