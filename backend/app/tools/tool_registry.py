"""Central registry managing available tools, schema export, and safe execution."""

import logging
from typing import Any

from app.tools.base_tool import BaseTool, ToolDefinition, ToolExecutionResult

logger = logging.getLogger(__name__)


class ToolNotFoundError(KeyError):
    """Raised when attempting to access or invoke an unregistered tool."""


class ToolRegistry:
    """Central registry for registering, discovering, and safely invoking tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool, *, replace: bool = False) -> BaseTool:
        """Register a BaseTool instance by its unique name."""
        if not isinstance(tool, BaseTool):
            raise TypeError("Only BaseTool instances can be registered.")
        if tool.name in self._tools and not replace:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool
        logger.debug("Registered tool: %s", tool.name)
        return tool

    def unregister(self, name: str) -> None:
        """Remove a registered tool by name if present."""
        self._tools.pop(name, None)

    def has_tool(self, name: str) -> bool:
        """Return True if a tool with the given name is registered."""
        return name in self._tools

    def get_tool(self, name: str) -> BaseTool:
        """Return a registered tool or raise ToolNotFoundError."""
        if name not in self._tools:
            raise ToolNotFoundError(f"Tool '{name}' is not registered.")
        return self._tools[name]

    def list_tools(self) -> list[str]:
        """Return all registered tool names."""
        return list(self._tools.keys())

    def get_tool_definitions(self) -> list[ToolDefinition]:
        """Export model-independent tool descriptions and input schemas."""
        return [tool.get_definition() for tool in self._tools.values()]

    async def execute_tool(
        self,
        name: str,
        raw_arguments: dict[str, Any] | str | None = None,
    ) -> ToolExecutionResult:
        """Execute only registered tools, rejecting unknown names gracefully."""
        if not self.has_tool(name):
            logger.warning("Rejected unregistered tool invocation: tool=%s", name)
            return ToolExecutionResult(
                tool_name=name,
                success=False,
                error=f"Tool '{name}' is not registered. Available tools: {self.list_tools()}",
            )

        tool = self._tools[name]
        return await tool.run(raw_arguments)
