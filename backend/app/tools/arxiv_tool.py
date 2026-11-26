"""arXiv preprint search tool delegating to ArxivService."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services.arxiv_service import ArxivService, get_arxiv_service
from app.services.research_http import ResearchAPIError
from app.tools.base_tool import BaseTool, ToolExecutionError


class ArxivSearchInput(BaseModel):
    """Input schema for searching preprints on arXiv."""

    query: str = Field(..., min_length=1, description="Search query for arXiv papers")
    max_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of arXiv papers to return",
    )
    sort_by: Literal["relevance", "lastUpdatedDate", "submittedDate"] = Field(
        default="relevance",
        description="Result sort criteria",
    )


class ArxivTool(BaseTool):
    """Search academic preprints on arXiv."""

    name = "arxiv_search"
    description = (
        "Search arXiv for computer science, AI, mathematics, and physics preprints "
        "by topic, title, or author."
    )
    input_schema = ArxivSearchInput

    def __init__(self, service: ArxivService | None = None) -> None:
        super().__init__()
        self._service = service

    def _get_service(self) -> ArxivService:
        return self._service or get_arxiv_service(get_settings())

    async def execute(self, params: ArxivSearchInput) -> dict[str, Any]:
        """Execute an arXiv search and return normalized ResearchSource results."""
        try:
            result = await self._get_service().search(
                query=params.query,
                max_results=params.max_results,
                sort_by=params.sort_by,
            )
            return result.model_dump()
        except ResearchAPIError as exc:
            raise ToolExecutionError(exc.message) from exc
