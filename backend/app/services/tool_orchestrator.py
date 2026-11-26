"""Model-independent tool-calling orchestration loop with iteration safeguards."""

import logging
from typing import Any

from app.services.llm_service import ToolCapableLLM
from app.tools.base_tool import ToolCallRequest
from app.tools.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

DEFAULT_TOOL_SYSTEM_PROMPT = (
    "You are an AI Research Assistant with access to external tools. "
    "Select only the tool(s) that directly match the user's question, and do not "
    "call tools when you already have enough information to answer accurately. "
    "Once you receive tool results, synthesize a concise, factual response."
)


class ToolCallingOrchestrator:
    """Coordinates multi-turn LLM reasoning with validated ToolRegistry execution."""

    def __init__(
        self,
        llm_client: ToolCapableLLM,
        registry: ToolRegistry,
        max_iterations: int = 5,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        self.llm_client = llm_client
        self.registry = registry
        self.max_iterations = max_iterations

    async def run(
        self,
        prompt: str | None = None,
        *,
        messages: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
        max_iterations: int | None = None,
        temperature: float | None = None,
        think: bool | None = None,
    ) -> dict[str, Any]:
        """Run iterative LLM tool-selection and execution up to max_iterations."""
        limit = max_iterations if max_iterations is not None else self.max_iterations
        if limit < 1:
            raise ValueError("max_iterations must be at least 1.")

        tool_definitions = self.registry.get_tool_definitions()
        history: list[dict[str, Any]] = []
        history.append({"role": "system", "content": system_prompt or DEFAULT_TOOL_SYSTEM_PROMPT})
        if messages:
            history.extend(messages)
        if prompt:
            history.append({"role": "user", "content": prompt})

        tool_trace: list[dict[str, Any]] = []
        last_turn: dict[str, Any] = {}

        for iteration in range(1, limit + 1):
            last_turn = await self.llm_client.generate_with_tools(
                messages=history,
                tools=tool_definitions,
                temperature=temperature,
                think=think,
            )
            history.append(self.llm_client.format_assistant_tool_message(last_turn))

            tool_calls: list[ToolCallRequest] = last_turn.get("tool_calls") or []
            if not tool_calls:
                return {
                    "model": last_turn.get("model", ""),
                    "content": last_turn.get("content", ""),
                    "thinking": last_turn.get("thinking"),
                    "tool_calls": tool_trace,
                    "iterations": iteration,
                    "stopped_reason": "completed",
                    "done_reason": last_turn.get("done_reason"),
                    "eval_count": last_turn.get("eval_count"),
                    "total_duration_ms": last_turn.get("total_duration_ms"),
                }

            for call in tool_calls:
                logger.info(
                    "Executing requested tool: iteration=%d/%d tool=%s call_id=%s",
                    iteration,
                    limit,
                    call.name,
                    call.id,
                )
                result = await self.registry.execute_tool(call.name, call.arguments)
                tool_trace.append(
                    {
                        "iteration": iteration,
                        "call_id": call.id,
                        "tool_name": call.name,
                        "arguments": call.arguments,
                        "success": result.success,
                        "data": result.data,
                        "error": result.error,
                        "duration_ms": result.duration_ms,
                    }
                )
                history.append(self.llm_client.format_tool_result_message(call, result))

        logger.warning(
            "Reached max tool-calling iterations (%d); stopping to prevent infinite loop.",
            limit,
        )
        fallback_content = (last_turn.get("content") or "").strip() or (
            f"Stopped after reaching the maximum tool-call iteration limit ({limit})."
        )
        return {
            "model": last_turn.get("model", ""),
            "content": fallback_content,
            "thinking": last_turn.get("thinking"),
            "tool_calls": tool_trace,
            "iterations": limit,
            "stopped_reason": "max_iterations",
            "done_reason": last_turn.get("done_reason"),
            "eval_count": last_turn.get("eval_count"),
            "total_duration_ms": last_turn.get("total_duration_ms"),
        }
