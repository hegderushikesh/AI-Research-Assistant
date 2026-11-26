"""Shared async HTTP retry/rate-limit handling and TTL cache for research APIs."""

import asyncio
from collections import OrderedDict
import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class ResearchAPIError(Exception):
    """Base error raised by external research API integrations."""

    status_code: int = 502

    def __init__(
        self,
        provider: str,
        message: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class ResearchConfigError(ResearchAPIError):
    """Raised when a required API key or configuration setting is missing."""

    status_code = 503


class ResearchRateLimitError(ResearchAPIError):
    """Raised when an upstream API rejects requests due to rate limiting."""

    status_code = 429


class ResearchTimeoutError(ResearchAPIError):
    """Raised when an upstream research API request exceeds its timeout."""

    status_code = 504


class TTLCache:
    """Bounded in-memory LRU cache with per-entry TTL expiration."""

    def __init__(self, ttl_seconds: int = 300, max_size: int = 128) -> None:
        self.ttl_seconds = max(0, ttl_seconds)
        self.max_size = max(1, max_size)
        self._entries: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        """Return cached value if present and unexpired, otherwise None."""
        if self.ttl_seconds <= 0 or key not in self._entries:
            return None
        expires_at, value = self._entries[key]
        if time.monotonic() > expires_at:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return value

    def set(self, key: str, value: Any) -> None:
        """Insert or refresh an entry while enforcing max_size."""
        if self.ttl_seconds <= 0:
            return
        self._entries[key] = (time.monotonic() + self.ttl_seconds, value)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        """Remove all cached entries."""
        self._entries.clear()


def _compute_retry_delay(
    response: httpx.Response | None,
    attempt: int,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
) -> float:
    """Honor Retry-After header when numeric, otherwise use exponential backoff."""
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(max(float(retry_after), 0.1), max_delay)
            except ValueError:
                pass
    return min(base_delay * (2**attempt), max_delay)


async def request_with_retry(
    *,
    provider: str,
    method: str,
    url: str,
    timeout_seconds: float = 15.0,
    max_retries: int = 2,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> httpx.Response:
    """Execute an async HTTP request with retries, timeouts, and rate-limit handling."""
    merged_headers = {"User-Agent": "AIResearchAssistant/0.1.0", **(headers or {})}
    timeout = httpx.Timeout(timeout=timeout_seconds, connect=min(5.0, timeout_seconds))

    last_exc: Exception | None = None
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        headers=merged_headers,
    ) as client:
        for attempt in range(max_retries + 1):
            try:
                response = await client.request(
                    method=method,
                    url=url,
                    params=params,
                    json=json_body,
                )
            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt < max_retries:
                    delay = _compute_retry_delay(None, attempt)
                    logger.warning(
                        "%s request timed out (attempt %d/%d); retrying in %.2fs",
                        provider,
                        attempt + 1,
                        max_retries + 1,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise ResearchTimeoutError(
                    provider,
                    f"{provider} request timed out after {max_retries + 1} attempt(s).",
                ) from exc
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < max_retries:
                    delay = _compute_retry_delay(None, attempt)
                    logger.warning(
                        "%s HTTP error (attempt %d/%d): %s; retrying in %.2fs",
                        provider,
                        attempt + 1,
                        max_retries + 1,
                        exc,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise ResearchAPIError(
                    provider,
                    f"{provider} network failure: {exc}",
                ) from exc

            if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                delay = _compute_retry_delay(response, attempt)
                logger.warning(
                    "%s returned HTTP %d (attempt %d/%d); retrying in %.2fs",
                    provider,
                    response.status_code,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            if response.status_code == 429:
                raise ResearchRateLimitError(
                    provider,
                    f"{provider} API rate limit exceeded (HTTP 429). Please retry later.",
                )

            if response.status_code >= 400:
                detail = response.text[:300].strip()
                raise ResearchAPIError(
                    provider,
                    f"{provider} API returned HTTP {response.status_code}: {detail or 'Error'}",
                    status_code=404 if response.status_code == 404 else 502,
                )

            return response

    raise ResearchAPIError(provider, f"{provider} request failed: {last_exc}")
