"""Model-independent tool-calling framework and free research tool implementations."""

from app.tools.arxiv_tool import ArxivTool
from app.tools.base_tool import (
    BaseTool,
    ToolCallRequest,
    ToolDefinition,
    ToolError,
    ToolExecutionError,
    ToolExecutionResult,
    ToolValidationError,
)
from app.tools.crossref_tool import CrossrefTool
from app.tools.openalex_tool import OpenAlexTool
from app.tools.pubmed_tool import PubMedTool
from app.tools.semantic_scholar_tool import SemanticScholarTool
from app.tools.tool_registry import ToolNotFoundError, ToolRegistry
from app.tools.web_search_tool import WebSearchTool


def create_default_tool_registry() -> ToolRegistry:
    """Create a ToolRegistry populated by self-registering free research tools."""
    registry = ToolRegistry()
    for tool in (
        WebSearchTool(),
        ArxivTool(),
        OpenAlexTool(),
        CrossrefTool(),
        PubMedTool(),
    ):
        tool.register(registry)
    return registry


__all__ = [
    "ArxivTool",
    "BaseTool",
    "CrossrefTool",
    "OpenAlexTool",
    "PubMedTool",
    "SemanticScholarTool",
    "ToolCallRequest",
    "ToolDefinition",
    "ToolError",
    "ToolExecutionError",
    "ToolExecutionResult",
    "ToolNotFoundError",
    "ToolRegistry",
    "ToolValidationError",
    "WebSearchTool",
    "create_default_tool_registry",
]
