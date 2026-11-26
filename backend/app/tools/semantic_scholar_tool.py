"""Semantic Scholar search tool delegating to SemanticScholarService."""

from typing import Any

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services.research_http import ResearchAPIError
from app.services.semantic_scholar_service import (
    SemanticScholarService,
    get_semantic_scholar_service,
)
from app.tools.base_tool import BaseTool, ToolExecutionError


class SemanticScholarSearchInput(BaseModel):
    """Input schema for searching papers on Semantic Scholar."""

    query: str = Field(..., min_length=1, description="Search query for scientific literature")
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of papers to return",
    )
    year: str | None = Field(
        default=None,
        description="Optional publication year or range (e.g. '2024' or '2021-2025')",
    )


class SemanticScholarTool(BaseTool):
    """Search scientific literature and citation metadata via Semantic Scholar."""

    name = "semantic_scholar_search"
    description = (
        "Search Semantic Scholar for peer-reviewed papers, citation counts, venues, "
        "and abstracts across scientific disciplines."
    )
    input_schema = SemanticScholarSearchInput

    def __init__(self, service: SemanticScholarService | None = None) -> None:
        super().__init__()
        self._service = service

    def _get_service(self) -> SemanticScholarService:
        return self._service or get_semantic_scholar_service(get_settings())

    async def execute(self, params: SemanticScholarSearchInput) -> dict[str, Any]:
        """Execute a Semantic Scholar search and return normalized ResearchSource results."""
        try:
            result = await self._get_service().search(
                query=params.query,
                limit=params.limit,
                year=params.year,
            )
            return result.model_dump()
        except ResearchAPIError as exc:
            raise ToolExecutionError(exc.message) from exc
