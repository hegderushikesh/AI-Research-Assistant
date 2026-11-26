"""Crossref DOI and bibliographic metadata lookup tool delegating to CrossrefService."""

from typing import Any

from pydantic import BaseModel, Field, model_validator

from app.core.config import get_settings
from app.services.crossref_service import CrossrefService, get_crossref_service
from app.services.research_http import ResearchAPIError
from app.tools.base_tool import BaseTool, ToolExecutionError


class CrossrefSearchInput(BaseModel):
    """Input schema for Crossref work search or direct DOI lookup."""

    query: str | None = Field(
        default=None,
        description="Bibliographic search query (title, author, or topic)",
    )
    doi: str | None = Field(
        default=None,
        description="Exact DOI identifier (e.g. '10.1038/nature12373')",
    )
    rows: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum records to return when searching by query",
    )

    @model_validator(mode="after")
    def validate_query_or_doi(self) -> "CrossrefSearchInput":
        """Ensure either a search query or a DOI is provided."""
        if not (self.query and self.query.strip()) and not (self.doi and self.doi.strip()):
            raise ValueError("Either 'query' or 'doi' must be provided.")
        return self


class CrossrefTool(BaseTool):
    """Look up DOI records and publisher metadata using CrossrefService."""

    name = "crossref_search"
    description = (
        "Look up DOI records, journal publication metadata, publishers, and "
        "bibliographic citations via Crossref."
    )
    input_schema = CrossrefSearchInput

    def __init__(self, service: CrossrefService | None = None) -> None:
        super().__init__()
        self._service = service

    def _get_service(self) -> CrossrefService:
        return self._service or get_crossref_service(get_settings())

    async def execute(self, params: CrossrefSearchInput) -> dict[str, Any]:
        """Execute a Crossref search/lookup and return normalized ResearchSource results."""
        try:
            result = await self._get_service().search(
                query=params.query,
                doi=params.doi,
                rows=params.rows,
            )
            return result.model_dump()
        except ResearchAPIError as exc:
            raise ToolExecutionError(exc.message) from exc
