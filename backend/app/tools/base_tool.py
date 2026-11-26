"""Model-independent base interface and contracts for research assistant tools."""

from abc import ABC, abstractmethod
import json
import logging
import time
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, ValidationError

if TYPE_CHECKING:
    from app.tools.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)


class ToolError(Exception):
    """Base exception for tool validation and execution errors."""


class ToolValidationError(ToolError):
    """Raised when tool arguments fail schema validation or JSON parsing."""


class ToolExecutionError(ToolError):
    """Raised when a tool fails during execution."""


class ToolDefinition(BaseModel):
    """Model-independent specification exposed to LLMs for tool selection."""

    name: str
    description: str
    parameters: dict[str, Any]


class ToolCallRequest(BaseModel):
    """Model-independent representation of a tool invocation requested by an LLM."""

    id: str | None = None
    name: str
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class ToolExecutionResult(BaseModel):
    """Standardized envelope returned after validating and executing a tool."""

    tool_name: str
    success: bool
    data: Any = None
    error: str | None = None
    duration_ms: float | None = None


class BaseTool(ABC):
    """Abstract base class defining the contract all assistant tools must implement."""

    name: str
    description: str
    input_schema: type[BaseModel]

    def __init__(self) -> None:
        if not getattr(self, "name", "").strip():
            raise ValueError(f"{self.__class__.__name__} must define a non-empty 'name'.")
        if not getattr(self, "description", "").strip():
            raise ValueError(f"{self.__class__.__name__} must define a non-empty 'description'.")
        schema = getattr(self, "input_schema", None)
        if schema is None or not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise ValueError(
                f"{self.__class__.__name__} must define 'input_schema' as a Pydantic BaseModel subclass."
            )

    def register(self, registry: "ToolRegistry", *, replace: bool = False) -> "BaseTool":
        """Register this tool instance with the provided ToolRegistry."""
        return registry.register(self, replace=replace)

    def get_definition(self) -> ToolDefinition:
        """Return a model-independent schema descriptor for LLM tool discovery."""
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.input_schema.model_json_schema(),
        )

    def validate_arguments(self, raw_arguments: dict[str, Any] | str | None) -> BaseModel:
        """Parse and validate raw tool arguments against input_schema."""
        if raw_arguments is None:
            parsed: dict[str, Any] = {}
        elif isinstance(raw_arguments, str):
            stripped = raw_arguments.strip()
            if not stripped:
                parsed = {}
            else:
                try:
                    decoded = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ToolValidationError(
                        f"Malformed JSON arguments for tool '{self.name}': {exc}"
                    ) from exc
                if not isinstance(decoded, dict):
                    raise ToolValidationError(
                        f"Arguments for tool '{self.name}' must decode to a JSON object."
                    )
                parsed = decoded
        elif isinstance(raw_arguments, dict):
            parsed = raw_arguments
        else:
            raise ToolValidationError(
                f"Arguments for tool '{self.name}' must be a dict or JSON string."
            )

        try:
            return self.input_schema.model_validate(parsed)
        except ValidationError as exc:
            raise ToolValidationError(
                f"Invalid arguments for tool '{self.name}': {exc}"
            ) from exc

    @abstractmethod
    async def execute(self, params: BaseModel) -> Any:
        """Execute the tool using validated input parameters."""

    async def run(self, raw_arguments: dict[str, Any] | str | None) -> ToolExecutionResult:
        """Validate arguments, invoke execute(), log telemetry, and capture errors."""
        started = time.perf_counter()
        logger.info("Tool invocation started: tool=%s raw_args=%r", self.name, raw_arguments)

        try:
            validated_params = self.validate_arguments(raw_arguments)
            output = await self.execute(validated_params)
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "Tool invocation succeeded: tool=%s duration_ms=%.2f",
                self.name,
                duration_ms,
            )
            return ToolExecutionResult(
                tool_name=self.name,
                success=True,
                data=output,
                duration_ms=duration_ms,
            )
        except ToolValidationError as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.warning(
                "Tool validation failed: tool=%s duration_ms=%.2f error=%s",
                self.name,
                duration_ms,
                exc,
            )
            return ToolExecutionResult(
                tool_name=self.name,
                success=False,
                error=str(exc),
                duration_ms=duration_ms,
            )
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.exception(
                "Tool execution failed: tool=%s duration_ms=%.2f error=%s",
                self.name,
                duration_ms,
                exc,
            )
            return ToolExecutionResult(
                tool_name=self.name,
                success=False,
                error=f"Tool '{self.name}' execution error: {exc}",
                duration_ms=duration_ms,
            )
