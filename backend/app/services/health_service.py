"""Service helpers for system health diagnostics."""

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.database.session import check_database_connection
from app.schemas.health import HealthResponse, LLMConfigStatus


def get_health_status(db: Session, settings: Settings) -> HealthResponse:
    """Collect application, database, and configured LLM status."""
    db_ok = check_database_connection(db)
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        database="connected" if db_ok else "error",
        llm=LLMConfigStatus(
            provider="ollama",
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
        ),
    )
