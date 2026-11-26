"""Local LLM integration service communicating with Ollama over HTTP."""

from collections.abc import AsyncIterator
import json
import logging
from typing import Any, Protocol

from fastapi import Depends
import httpx
from pydantic import BaseModel, ValidationError

from app.core.config import Settings, get_settings
from app.tools.base_tool import ToolCallRequest, ToolDefinition, ToolExecutionResult

logger = logging.getLogger(__name__)


class LLMServiceError(Exception):
    """Base exception for local LLM service failures."""

    status_code: int = 502

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class LLMConnectionError(LLMServiceError):
    """Raised when the local Ollama server cannot be reached."""

    status_code = 503


class LLMTimeoutError(LLMServiceError):
    """Raised when an Ollama HTTP request exceeds the configured timeout."""

    status_code = 504


class LLMModelNotFoundError(LLMServiceError):
    """Raised when the configured model is not available in Ollama."""

    status_code = 404


class LLMResponseError(LLMServiceError):
    """Raised when Ollama returns an unexpected status or malformed payload."""

    status_code = 502


class ToolCapableLLM(Protocol):
    """Model-independent protocol for any LLM client supporting tool calling."""

    async def generate_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
        temperature: float | None = None,
        think: bool | None = None,
    ) -> dict[str, Any]:
        """Run one reasoning turn with available tool definitions."""

    def format_assistant_tool_message(self, turn_response: dict[str, Any]) -> dict[str, Any]:
        """Convert a model turn response into an assistant history message."""

    def format_tool_result_message(
        self,
        tool_call: ToolCallRequest,
        result: ToolExecutionResult,
    ) -> dict[str, Any]:
        """Convert a ToolExecutionResult into a tool-role message for the LLM."""


class OllamaLLMService:
    """Async HTTP client for local Ollama inference using configured Qwen models."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 120.0,
        connect_timeout_seconds: float = 5.0,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        cleaned_model = model.strip()
        if not cleaned_url:
            raise ValueError("base_url must be provided via configuration.")
        if not cleaned_model:
            raise ValueError("model must be provided via configuration.")

        self.base_url = cleaned_url
        self.model = cleaned_model
        self.timeout = httpx.Timeout(
            timeout=timeout_seconds,
            connect=connect_timeout_seconds,
        )

    @staticmethod
    def _build_messages(
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
    ) -> list[dict[str, Any]]:
        """Normalize prompt/history inputs into Ollama chat message dicts."""
        built: list[dict[str, Any]] = []
        if system_prompt:
            built.append({"role": "system", "content": system_prompt})
        if messages:
            built.extend(messages)
        if prompt:
            built.append({"role": "user", "content": prompt})
        if not built:
            raise ValueError("Either prompt or messages must be non-empty.")
        return built

    def _build_chat_payload(
        self,
        *,
        prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
        model: str | None = None,
        stream: bool = False,
        response_format: str | dict[str, Any] | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        think: bool | None = None,
    ) -> dict[str, Any]:
        """Construct the JSON payload for Ollama's /api/chat endpoint."""
        target_model = (model or self.model).strip()
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": self._build_messages(
                prompt=prompt,
                messages=messages,
                system_prompt=system_prompt,
            ),
            "stream": stream,
        }
        if response_format is not None:
            payload["format"] = response_format
        if tools:
            payload["tools"] = self._to_ollama_tools(tools)
        if temperature is not None:
            payload["options"] = {"temperature": temperature}
        if think is not None:
            payload["think"] = think
        return payload

    @staticmethod
    def _to_ollama_tools(tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        """Adapt model-independent ToolDefinitions to Ollama's function-calling schema."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

    @staticmethod
    def _parse_tool_calls(message: dict[str, Any]) -> list[ToolCallRequest]:
        """Extract model-independent ToolCallRequest objects from an Ollama message."""
        raw_calls = message.get("tool_calls") or []
        parsed_calls: list[ToolCallRequest] = []

        if isinstance(raw_calls, list) and raw_calls:
            for item in raw_calls:
                if not isinstance(item, dict):
                    continue
                fn = item.get("function") if isinstance(item.get("function"), dict) else item
                name = str(fn.get("name", "")).strip()
                if not name:
                    continue
                arguments = fn.get("arguments", {})
                parsed_calls.append(
                    ToolCallRequest(
                        id=item.get("id"),
                        name=name,
                        arguments=arguments if arguments is not None else {},
                    )
                )
            return parsed_calls

        content = (message.get("content") or "").strip()
        if content.startswith("{") and content.endswith("}"):
            try:
                decoded = json.loads(content)
            except json.JSONDecodeError:
                return []
            if isinstance(decoded, dict):
                tool_name = decoded.get("tool_name") or decoded.get("name")
                if isinstance(tool_name, str) and tool_name.strip() and "arguments" in decoded:
                    parsed_calls.append(
                        ToolCallRequest(
                            name=tool_name.strip(),
                            arguments=decoded["arguments"],
                        )
                    )

        return parsed_calls

    @staticmethod
    def _raise_for_ollama_status(status_code: int, detail: str, model: str) -> None:
        """Translate non-2xx Ollama HTTP responses into typed domain exceptions."""
        if status_code == 404:
            raise LLMModelNotFoundError(
                f"Model '{model}' is not available in Ollama. Pull it locally first ({detail})."
            )
        raise LLMResponseError(
            f"Ollama returned HTTP {status_code}: {detail or 'Unexpected error'}."
        )

    @classmethod
    def _parse_chat_result(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Extract normalized fields from a non-streaming Ollama /api/chat payload."""
        message = data.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise LLMResponseError("Ollama response did not contain a valid message payload.")

        total_duration_ns = data.get("total_duration")
        total_duration_ms = (
            round(total_duration_ns / 1_000_000, 2)
            if isinstance(total_duration_ns, (int, float))
            else None
        )

        return {
            "model": data.get("model", ""),
            "content": message.get("content", ""),
            "thinking": message.get("thinking"),
            "tool_calls": cls._parse_tool_calls(message),
            "raw_assistant_message": message,
            "done_reason": data.get("done_reason"),
            "eval_count": data.get("eval_count"),
            "total_duration_ms": total_duration_ms,
        }

    @staticmethod
    def _model_matches(target: str, installed_names: list[str]) -> bool:
        """Match exact model tag or implicit ':latest' tag against installed models."""
        if target in installed_names:
            return True
        if ":" not in target and f"{target}:latest" in installed_names:
            return True
        return False

    async def check_model_availability(self, model: str | None = None) -> dict[str, Any]:
        """Check whether Ollama is reachable and the target model is installed locally."""
        target_model = (model or self.model).strip()
        tags_url = f"{self.base_url}/api/tags"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(tags_url)
                response.raise_for_status()
                payload = response.json()
        except httpx.ConnectError as exc:
            return {
                "reachable": False,
                "available": False,
                "model": target_model,
                "base_url": self.base_url,
                "installed_models": [],
                "error": f"Could not connect to Ollama at {self.base_url}: {exc}",
            }
        except httpx.TimeoutException as exc:
            return {
                "reachable": False,
                "available": False,
                "model": target_model,
                "base_url": self.base_url,
                "installed_models": [],
                "error": f"Timed out checking Ollama at {self.base_url}: {exc}",
            }
        except (httpx.HTTPStatusError, ValueError) as exc:
            return {
                "reachable": False,
                "available": False,
                "model": target_model,
                "base_url": self.base_url,
                "installed_models": [],
                "error": f"Invalid response from Ollama at {self.base_url}: {exc}",
            }

        raw_models = payload.get("models", [])
        installed_models = [
            entry.get("name") or entry.get("model")
            for entry in raw_models
            if isinstance(entry, dict) and (entry.get("name") or entry.get("model"))
        ]
        available = self._model_matches(target_model, installed_models)

        return {
            "reachable": True,
            "available": available,
            "model": target_model,
            "base_url": self.base_url,
            "installed_models": installed_models,
            "error": None
            if available
            else f"Model '{target_model}' not found in local Ollama registry.",
        }

    async def generate_response(
        self,
        prompt: str | None = None,
        *,
        messages: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        think: bool | None = None,
    ) -> dict[str, Any]:
        """Generate a single non-streaming chat completion from local Ollama."""
        payload = self._build_chat_payload(
            prompt=prompt,
            messages=messages,
            system_prompt=system_prompt,
            model=model,
            stream=False,
            temperature=temperature,
            think=think,
        )
        return await self._post_chat(payload)

    async def generate_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
        model: str | None = None,
        temperature: float | None = None,
        think: bool | None = None,
    ) -> dict[str, Any]:
        """Execute one chat turn exposing available tool schemas to Ollama."""
        payload = self._build_chat_payload(
            messages=messages,
            model=model,
            stream=False,
            tools=tools,
            temperature=temperature,
            think=think,
        )
        return await self._post_chat(payload)

    @staticmethod
    def format_assistant_tool_message(turn_response: dict[str, Any]) -> dict[str, Any]:
        """Format an assistant turn (including tool_calls) for Ollama chat history."""
        raw_msg = turn_response.get("raw_assistant_message")
        if isinstance(raw_msg, dict):
            return raw_msg
        return {
            "role": "assistant",
            "content": turn_response.get("content", ""),
        }

    @staticmethod
    def format_tool_result_message(
        tool_call: ToolCallRequest,
        result: ToolExecutionResult,
    ) -> dict[str, Any]:
        """Format a ToolExecutionResult as an Ollama 'tool' role message."""
        message: dict[str, Any] = {
            "role": "tool",
            "tool_name": tool_call.name,
            "content": result.model_dump_json(),
        }
        if tool_call.id:
            message["tool_call_id"] = tool_call.id
        return message

    async def generate_structured_response(
        self,
        prompt: str | None = None,
        *,
        response_schema: type[BaseModel] | dict[str, Any] | None = None,
        messages: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        think: bool | None = None,
    ) -> dict[str, Any]:
        """Generate and parse a JSON-structured response using Ollama's format constraint."""
        if isinstance(response_schema, type) and issubclass(response_schema, BaseModel):
            ollama_format: str | dict[str, Any] = response_schema.model_json_schema()
        elif isinstance(response_schema, dict):
            ollama_format = response_schema
        else:
            ollama_format = "json"

        payload = self._build_chat_payload(
            prompt=prompt,
            messages=messages,
            system_prompt=system_prompt,
            model=model,
            stream=False,
            response_format=ollama_format,
            temperature=temperature,
            think=think,
        )
        result = await self._post_chat(payload)

        raw_content = result["content"].strip()
        try:
            parsed_json = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(
                f"Model returned invalid JSON for structured output: {exc}"
            ) from exc

        if isinstance(response_schema, type) and issubclass(response_schema, BaseModel):
            try:
                validated = response_schema.model_validate(parsed_json)
            except ValidationError as exc:
                raise LLMResponseError(
                    f"Structured JSON did not match schema {response_schema.__name__}: {exc}"
                ) from exc
            result["structured_output"] = validated.model_dump()
        else:
            result["structured_output"] = parsed_json

        return result

    async def stream_response(
        self,
        prompt: str | None = None,
        *,
        messages: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        think: bool | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream incremental NDJSON chat chunks from Ollama's /api/chat endpoint."""
        payload = self._build_chat_payload(
            prompt=prompt,
            messages=messages,
            system_prompt=system_prompt,
            model=model,
            stream=True,
            temperature=temperature,
            think=think,
        )
        target_model = payload["model"]
        chat_url = f"{self.base_url}/api/chat"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream("POST", chat_url, json=payload) as response:
                    if response.status_code >= 400:
                        error_bytes = await response.aread()
                        detail = error_bytes.decode("utf-8", errors="replace").strip()
                        self._raise_for_ollama_status(response.status_code, detail, target_model)

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise LLMResponseError(
                                f"Received malformed NDJSON chunk from Ollama: {exc}"
                            ) from exc

                        message = chunk.get("message") or {}
                        yield {
                            "model": chunk.get("model", target_model),
                            "content": message.get("content", ""),
                            "thinking": message.get("thinking"),
                            "done": bool(chunk.get("done", False)),
                            "done_reason": chunk.get("done_reason"),
                        }
        except httpx.ConnectError as exc:
            raise LLMConnectionError(
                f"Failed to connect to Ollama at {self.base_url}. Ensure Ollama is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Streaming request to Ollama at {self.base_url} timed out."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMResponseError(f"HTTP error communicating with Ollama: {exc}") from exc

    async def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute a single POST /api/chat call with unified error handling."""
        target_model = payload["model"]
        chat_url = f"{self.base_url}/api/chat"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(chat_url, json=payload)
        except httpx.ConnectError as exc:
            raise LLMConnectionError(
                f"Failed to connect to Ollama at {self.base_url}. Ensure Ollama is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Request to Ollama at {self.base_url} timed out."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMResponseError(f"HTTP error communicating with Ollama: {exc}") from exc

        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            self._raise_for_ollama_status(response.status_code, detail, target_model)

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMResponseError("Ollama returned invalid JSON response.") from exc

        return self._parse_chat_result(data)

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        """Extract Ollama's JSON 'error' field or fall back to plain text."""
        try:
            body = response.json()
            if isinstance(body, dict) and "error" in body:
                return str(body["error"])
        except ValueError:
            pass
        return response.text.strip()


def get_llm_service(settings: Settings = Depends(get_settings)) -> OllamaLLMService:
    """FastAPI dependency returning an OllamaLLMService configured from env settings."""
    return OllamaLLMService(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        connect_timeout_seconds=settings.ollama_connect_timeout_seconds,
    )
