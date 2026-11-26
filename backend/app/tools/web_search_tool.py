"""Web search tool powered by the Tavily Web Search API service."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services.research_http import ResearchAPIError
from app.services.tavily_service import TavilyService, get_tavily_service
from app.tools.base_tool import BaseTool, ToolExecutionError


class WebSearchInput(BaseModel):
    """Input schema for Tavily internet search."""

    query: str = Field(..., min_length=1, description="General web search query")
    max_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of search results to return",
    )
    search_depth: Literal["basic", "advanced"] = Field(
        default="basic",
        description="Search depth ('basic' or 'advanced')",
    )
    topic: Literal["general", "news"] = Field(
        default="general",
        description="Search vertical ('general' or 'news')",
    )


class WebSearchTool(BaseTool):
    """Search the internet via the Tavily Web Search API."""

    name = "web_search"
    description = (
        "Search the live internet using Tavily for current web pages, articles, "
        "titles, snippets, URLs, and publication dates."
    )
    input_schema = WebSearchInput

    def __init__(self, service: TavilyService | None = None) -> None:
        super().__init__()
        self._service = service

    def _get_service(self) -> TavilyService:
        return self._service or get_tavily_service(get_settings())

    async def execute(self, params: WebSearchInput) -> dict[str, Any]:
        """Execute a Tavily search and return normalized ResearchSource results."""
        try:
            result = await self._get_service().search(
                query=params.query,
                max_results=params.max_results,
                search_depth=params.search_depth,
                topic=params.topic,
                include_published_date=True,
                allow_fallback=True,
            )
            return result.model_dump()
        except ResearchAPIError as exc:
            raise ToolExecutionError(exc.message) from exc
