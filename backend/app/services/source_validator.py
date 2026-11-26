"""Validation helpers ensuring every ResearchSource contains required grounded fields."""

import logging
from urllib.parse import urlparse

from app.schemas.research import ResearchSource

logger = logging.getLogger(__name__)


def is_valid_http_url(url: str | None) -> bool:
    """Return True if url is a non-empty http(s) URL with a valid host."""
    if not url or not isinstance(url, str):
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def validate_source(source: ResearchSource) -> tuple[bool, list[str]]:
    """Validate required fields on a ResearchSource without fabricating missing values."""
    issues: list[str] = []

    if not source.title or not source.title.strip():
        issues.append("missing source title")

    if not is_valid_http_url(source.url):
        issues.append("missing or invalid original URL")

    if not source.source_type:
        issues.append("missing source_type")

    if not source.retrieved_date or not source.retrieved_date.strip():
        issues.append("missing retrieved_date")

    return len(issues) == 0, issues


def filter_valid_sources(
    sources: list[ResearchSource],
    *,
    provider: str | None = None,
) -> tuple[list[ResearchSource], int]:
    """Filter out invalid sources and log validation rejections."""
    valid: list[ResearchSource] = []
    rejected = 0

    for src in sources:
        ok, issues = validate_source(src)
        if not ok:
            rejected += 1
            logger.warning(
                "Rejected invalid source from provider=%s title=%r issues=%s",
                provider or src.source_type,
                src.title,
                issues,
            )
            continue
        valid.append(src)

    return valid, rejected
