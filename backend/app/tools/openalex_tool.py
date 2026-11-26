"""OpenAlex scholarly works search tool delegating to OpenAlexService."""

from typing import Any

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services.openalex_service import OpenAlexService, get_openalex_service
from app.services.research_http import ResearchAPIError
from app.tools.base_tool import BaseTool, ToolExecutionError


class OpenAlexSearchInput(BaseModel):
    """Input schema for searching scholarly works on OpenAlex."""

    query: str = Field(..., min_length=1, description="Scholarly search query for OpenAlex")
    page: int = Field(default=1, ge=1, le=100, description="Result page number")
    per_page: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum number of works to return per page",
    )


class OpenAlexTool(BaseTool):
    """Search scholarly works, institutions, DOIs, and citations via OpenAlex."""

    name = "openalex_search"
    description = (
        "Search OpenAlex for scholarly papers across all disciplines, including "
        "authors, institutions, DOIs, publication dates, and citation counts."
    )
    input_schema = OpenAlexSearchInput

    def __init__(self, service: OpenAlexService | None = None) -> None:
        super().__init__()
        self._service = service

    def _get_service(self) -> OpenAlexService:
        return self._service or get_openalex_service(get_settings())

    async def execute(self, params: OpenAlexSearchInput) -> dict[str, Any]:
        """Execute an OpenAlex search and return normalized ResearchSource results."""
        try:
            result = await self._get_service().search(
                query=params.query,
                page=params.page,
                per_page=params.per_page,
            )
            return result.model_dump()
        except ResearchAPIError as exc:
            raise ToolExecutionError(exc.message) from exc
