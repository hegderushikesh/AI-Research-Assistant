"""Deduplication service removing duplicate papers by DOI, arXiv ID, PMID, and URL."""

import re
from urllib.parse import urlparse

from app.schemas.research import ResearchSource

_ARXIV_VER_RE = re.compile(r"v\d+$", re.IGNORECASE)


def normalize_url(url: str | None) -> str | None:
    """Normalize URL scheme, host, and trailing slash for deduplication."""
    if not url:
        return None
    parsed = urlparse(url.strip())
    if not parsed.scheme or not parsed.netloc:
        return None
    path = parsed.path.rstrip("/")
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}{query}"


def normalize_arxiv_id(arxiv_id: str | None, url: str | None = None) -> str | None:
    """Extract canonical versionless arXiv identifier (e.g., '2401.12345')."""
    candidate = arxiv_id
    if not candidate and url and "arxiv.org/" in url.lower():
        candidate = url.rstrip("/").rsplit("/", 1)[-1]
    if not candidate:
        return None
    cleaned = candidate.strip().lower().removesuffix(".pdf")
    return _ARXIV_VER_RE.sub("", cleaned) or None


def _source_keys(source: ResearchSource) -> list[str]:
    """Build ordered canonical keys used to detect duplicate records across APIs."""
    keys: list[str] = []
    if source.doi:
        keys.append(f"doi:{source.doi.strip().lower()}")
    norm_arxiv = normalize_arxiv_id(source.arxiv_id, source.url)
    if norm_arxiv:
        keys.append(f"arxiv:{norm_arxiv}")
    if source.pmid:
        keys.append(f"pmid:{source.pmid.strip().lower()}")
    norm_url = normalize_url(source.url)
    if norm_url:
        keys.append(f"url:{norm_url}")
    if not keys and source.title:
        keys.append(f"title:{source.title.strip().lower()}")
    return keys


def _merge_missing_metadata(existing: ResearchSource, incoming: ResearchSource) -> ResearchSource:
    """Enrich an existing source with missing optional metadata from a duplicate without inventing."""
    updates: dict = {}
    if not existing.abstract and incoming.abstract:
        updates["abstract"] = incoming.abstract
    if not existing.snippet and incoming.snippet:
        updates["snippet"] = incoming.snippet
    if not existing.authors and incoming.authors:
        updates["authors"] = incoming.authors
    if not existing.institutions and incoming.institutions:
        updates["institutions"] = incoming.institutions
    if not existing.published_date and incoming.published_date:
        updates["published_date"] = incoming.published_date
    if existing.published_year is None and incoming.published_year is not None:
        updates["published_year"] = incoming.published_year
    if not existing.doi and incoming.doi:
        updates["doi"] = incoming.doi
    if not existing.pdf_url and incoming.pdf_url:
        updates["pdf_url"] = incoming.pdf_url
    if existing.citation_count is None and incoming.citation_count is not None:
        updates["citation_count"] = incoming.citation_count
    if not existing.journal and incoming.journal:
        updates["journal"] = incoming.journal
    if not existing.publisher and incoming.publisher:
        updates["publisher"] = incoming.publisher
    return existing.model_copy(update=updates) if updates else existing


def deduplicate_sources(sources: list[ResearchSource]) -> tuple[list[ResearchSource], int]:
    """Deduplicate sources across DOI, arXiv ID, PMID, and normalized URLs."""
    unique: list[ResearchSource] = []
    key_to_index: dict[str, int] = {}
    removed = 0

    for src in sources:
        keys = _source_keys(src)
        matched_idx: int | None = None
        for key in keys:
            if key in key_to_index:
                matched_idx = key_to_index[key]
                break

        if matched_idx is not None:
            removed += 1
            merged = _merge_missing_metadata(unique[matched_idx], src)
            unique[matched_idx] = merged
            for key in _source_keys(merged):
                key_to_index.setdefault(key, matched_idx)
            continue

        idx = len(unique)
        unique.append(src)
        for key in keys:
            key_to_index[key] = idx

    return unique, removed
