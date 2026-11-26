"""PubMed biomedical literature search tool delegating to PubMedService."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services.pubmed_service import PubMedService, get_pubmed_service
from app.services.research_http import ResearchAPIError
from app.tools.base_tool import BaseTool, ToolExecutionError


class PubMedSearchInput(BaseModel):
    """Input schema for searching biomedical articles via PubMed E-utilities."""

    query: str = Field(..., min_length=1, description="Biomedical search query for PubMed")
    max_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of PubMed articles to return",
    )
    sort: Literal["relevance", "pub_date"] = Field(
        default="relevance",
        description="Sort order ('relevance' or 'pub_date')",
    )


class PubMedTool(BaseTool):
    """Search biomedical and clinical research papers on PubMed."""

    name = "pubmed_search"
    description = (
        "Search PubMed E-utilities for biomedical, medical, clinical trial, and "
        "life-sciences papers returning PMIDs, titles, abstracts, authors, and dates."
    )
    input_schema = PubMedSearchInput

    def __init__(self, service: PubMedService | None = None) -> None:
        super().__init__()
        self._service = service

    def _get_service(self) -> PubMedService:
        return self._service or get_pubmed_service(get_settings())

    async def execute(self, params: PubMedSearchInput) -> dict[str, Any]:
        """Execute a PubMed search and return normalized ResearchSource results."""
        try:
            result = await self._get_service().search(
                query=params.query,
                max_results=params.max_results,
                sort=params.sort,
            )
            return result.model_dump()
        except ResearchAPIError as exc:
            raise ToolExecutionError(exc.message) from exc
