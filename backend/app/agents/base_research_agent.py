"""Shared single-step task execution base for Web and Academic research agents."""

import json
import logging
import re
from typing import Any

from app.schemas.plan import ResearchTask
from app.services.llm_service import LLMServiceError, OllamaLLMService
from app.tools.base_tool import ToolExecutionResult
from app.tools.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")


class BaseResearchTaskAgent:
    """Bounded single-step agent that prepares typed tool arguments and runs one tool."""

    agent_name: str = "research_task_agent"
    supported_tools: frozenset[str] = frozenset()

    def __init__(
        self,
        llm_service: OllamaLLMService,
        registry: ToolRegistry,
    ) -> None:
        self.llm_service = llm_service
        self.registry = registry

    def supports_tool(self, tool_name: str) -> bool:
        """Return True if this specialist agent handles the given tool."""
        return tool_name in self.supported_tools

    @staticmethod
    def _fallback_arguments(task: ResearchTask) -> dict[str, Any]:
        """Construct safe deterministic tool arguments when LLM extraction is skipped/fails."""
        if task.tool == "crossref_search":
            doi_match = _DOI_RE.search(task.description)
            if doi_match:
                return {"doi": doi_match.group(1)}
        return {"query": task.description}

    async def prepare_arguments(
        self,
        *,
        task: ResearchTask,
        original_question: str,
        dependency_context: dict[str, Any],
        use_llm: bool = True,
    ) -> tuple[dict[str, Any], int]:
        """Prepare validated tool arguments using at most one bounded LLM call."""
        if not use_llm or not self.registry.has_tool(task.tool):
            return self._fallback_arguments(task), 0

        tool = self.registry.get_tool(task.tool)
        schema = tool.input_schema.model_json_schema()
        context_snippet = (
            json.dumps(dependency_context, default=str)[:1200]
            if dependency_context
            else "None"
        )
        prompt = (
            f"Original user question: {original_question}\n"
            f"Subtask ({task.task_id}): {task.description}\n"
            f"Upstream context: {context_snippet}\n"
            f"Target tool: {tool.name} ({tool.description})\n"
            "Extract concise, accurate JSON arguments matching the schema."
        )

        try:
            result = await self.llm_service.generate_structured_response(
                prompt=prompt,
                response_schema=schema,
                system_prompt=(
                    "Extract only valid JSON arguments for the specified tool. "
                    "Use concise search keywords."
                ),
                temperature=0.0,
                think=False,
            )
            extracted = result.get("structured_output")
            if isinstance(extracted, dict):
                tool.validate_arguments(extracted)
                return extracted, 1
        except (LLMServiceError, Exception) as exc:
            logger.warning(
                "%s argument extraction fell back to deterministic query for %s: %s",
                self.agent_name,
                task.task_id,
                exc,
            )

        return self._fallback_arguments(task), 1

    async def execute_task(
        self,
        task: ResearchTask,
        arguments: dict[str, Any],
    ) -> ToolExecutionResult:
        """Execute exactly one registered tool call via ToolRegistry."""
        return await self.registry.execute_tool(task.tool, arguments)
