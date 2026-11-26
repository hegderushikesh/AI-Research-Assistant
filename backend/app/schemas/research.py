"""Normalized schemas for external research APIs and independent test endpoints."""

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

SourceType = Literal["web", "arxiv", "openalex", "crossref", "pubmed", "semantic_scholar"]
ProviderType = Literal["tavily", "arxiv", "openalex", "crossref", "pubmed", "semantic_scholar"]


class ResearchSource(BaseModel):
    """Unified normalized representation of a web or scholarly research source."""

    source_type: SourceType
    title: str
    url: str | None = None
    pdf_url: str | None = None
    snippet: str | None = None
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    institutions: list[str] = Field(default_factory=list)
    retrieved_date: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    published_date: str | None = None
    published_year: int | None = None
    journal: str | None = None
    publisher: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    pmid: str | None = None
    external_id: str | None = None
    citation_count: int | None = None
    score: float | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class ResearchSearchResult(BaseModel):
    """Normalized search result envelope returned by all research API services."""

    provider: ProviderType
    query: str
    total_results: int
    cached: bool = False
    available: bool = True
    notice: str | None = None
    sources: list[ResearchSource] = Field(default_factory=list)


class TavilySearchRequest(BaseModel):
    """Request body for POST /api/research/tavily."""

    query: str = Field(..., min_length=1)
    max_results: int = Field(default=5, ge=1, le=20)
    search_depth: Literal["basic", "advanced"] = "basic"
    topic: Literal["general", "news"] = "general"
    include_published_date: bool = True


class ArxivSearchRequest(BaseModel):
    """Request body for POST /api/research/arxiv."""

    query: str = Field(..., min_length=1)
    max_results: int = Field(default=5, ge=1, le=20)
    sort_by: Literal["relevance", "lastUpdatedDate", "submittedDate"] = "relevance"


class OpenAlexSearchRequest(BaseModel):
    """Request body for POST /api/research/openalex."""

    query: str = Field(..., min_length=1)
    page: int = Field(default=1, ge=1, le=100)
    per_page: int = Field(default=5, ge=1, le=50)


class SemanticScholarSearchRequest(BaseModel):
    """Request body for POST /api/research/semantic-scholar."""

    query: str = Field(..., min_length=1)
    limit: int = Field(default=5, ge=1, le=20)
    year: str | None = None


class CrossrefSearchRequest(BaseModel):
    """Request body for POST /api/research/crossref."""

    query: str | None = None
    doi: str | None = None
    rows: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def validate_query_or_doi(self) -> "CrossrefSearchRequest":
        """Require either a keyword query or an exact DOI."""
        if not (self.query and self.query.strip()) and not (self.doi and self.doi.strip()):
            raise ValueError("Either 'query' or 'doi' must be provided.")
        return self


class PubMedSearchRequest(BaseModel):
    """Request body for POST /api/research/pubmed."""

    query: str = Field(..., min_length=1)
    max_results: int = Field(default=5, ge=1, le=20)
    sort: Literal["relevance", "pub_date"] = "relevance"
