"""Unit tests for AcademicResearchAgent."""

from pydantic import BaseModel, Field
import pytest

from app.agents.academic_research_agent import AcademicResearchAgent
from app.schemas.plan import ResearchTask
from app.schemas.research import ResearchSearchResult, ResearchSource
from app.tools import BaseTool, ToolRegistry


class _ArxivIn(BaseModel):
    query: str = Field(..., min_length=1)
    max_results: int = 5


class _S2In(BaseModel):
    query: str = Field(..., min_length=1)
    limit: int = 5


class _StubArxiv(BaseTool):
    name = "arxiv_search"
    description = "Stub arXiv"
    input_schema = _ArxivIn

    async def execute(self, params: _ArxivIn) -> dict:
        return ResearchSearchResult(
            provider="arxiv",
            query=params.query,
            total_results=2,
            sources=[
                ResearchSource(
                    source_type="arxiv",
                    title="Unrelated Vision Study",
                    url="http://arxiv.org/abs/2401.00001v1",
                    authors=["Bob Jones"],
                    abstract="Convolutional networks for image segmentation.",
                    published_date="2024-01-01T00:00:00Z",
                    published_year=2024,
                    doi="10.1000/vision",
                    raw_metadata={"category": "cs.CV"},
                ),
                ResearchSource(
                    source_type="arxiv",
                    title="Retrieval-Augmented Generation for Knowledge Tasks",
                    url="http://arxiv.org/abs/2005.11401v4",
                    authors=["Patrick Lewis", "Ethan Perez"],
                    abstract="Retrieval-augmented generation improves factual accuracy.",
                    published_date="2020-05-22T00:00:00Z",
                    published_year=2020,
                    doi="10.48550/arXiv.2005.11401",
                    raw_metadata={"category": "cs.CL"},
                ),
            ],
        ).model_dump()


class _StubS2(BaseTool):
    name = "semantic_scholar_search"
    description = "Stub S2"
    input_schema = _S2In

    async def execute(self, params: _S2In) -> dict:
        return ResearchSearchResult(
            provider="semantic_scholar",
            query=params.query,
            total_results=2,
            sources=[
                # Same DOI as arXiv entry -> should deduplicate cleanly
                ResearchSource(
                    source_type="semantic_scholar",
                    title="Retrieval-Augmented Generation for Knowledge-Intensive NLP",
                    url="https://www.semanticscholar.org/paper/rag-2020",
                    authors=["Patrick Lewis"],
                    abstract="RAG with dense retrieval.",
                    published_date="2020-05-22",
                    published_year=2020,
                    doi="10.48550/arXiv.2005.11401",
                    citation_count=5000,
                ),
                ResearchSource(
                    source_type="semantic_scholar",
                    title="Graph Retrieval-Augmented Generation Survey",
                    url="https://www.semanticscholar.org/paper/graph-rag",
                    authors=["Jane Doe"],
                    abstract="Survey of retrieval augmented generation with graphs.",
                    published_date="2024-08-15",
                    published_year=2024,
                    citation_count=250,
                ),
            ],
        ).model_dump()


class _DummyLLM:
    async def generate_structured_response(self, **kwargs) -> dict:
        raise AssertionError("Not expected in deterministic ranking test")


@pytest.mark.anyio
async def test_academic_agent_searches_deduplicates_ranks_and_preserves_metadata():
    registry = ToolRegistry()
    _StubArxiv().register(registry)
    _StubS2().register(registry)

    agent = AcademicResearchAgent(_DummyLLM(), registry)
    result = await agent.search_papers(
        query="Retrieval-Augmented Generation",
        max_results=5,
    )

    assert result.tools_queried == ["arxiv_search", "semantic_scholar_search"]
    assert result.duplicates_removed == 1
    assert len(result.papers) == 3

    # Relevant RAG papers must outrank the unrelated vision paper.
    titles_in_order = [p.source.title for p in result.papers]
    assert titles_in_order[-1] == "Unrelated Vision Study"
    assert [p.rank for p in result.papers] == [1, 2, 3]

    # Original metadata is preserved intact.
    vision_paper = result.papers[-1].source
    assert vision_paper.raw_metadata == {"category": "cs.CV"}
    assert vision_paper.url == "http://arxiv.org/abs/2401.00001v1"
    assert vision_paper.doi == "10.1000/vision"


def test_academic_agent_process_task_result_ranks_single_tool_output():
    registry = ToolRegistry()
    _StubArxiv().register(registry)
    agent = AcademicResearchAgent(_DummyLLM(), registry)

    task = ResearchTask(
        task_id="task_1",
        description="Find arXiv papers on retrieval-augmented generation",
        tool="arxiv_search",
        priority=1,
    )
    raw_output = {
        "sources": [
            {
                "source_type": "arxiv",
                "title": "Unrelated Graph Theory",
                "url": "http://arxiv.org/abs/2301.00001",
                "authors": ["Author A"],
                "abstract": "Pure combinatorics.",
                "published_date": "2023-01-01",
            },
            {
                "source_type": "arxiv",
                "title": "Retrieval-Augmented Generation Benchmarks",
                "url": "http://arxiv.org/abs/2405.00002",
                "authors": ["Author B"],
                "abstract": "Evaluates retrieval augmented generation systems.",
                "published_date": "2024-05-01",
            },
        ]
    }

    processed = agent.process_task_result(
        task=task,
        original_question="Compare retrieval-augmented generation benchmarks",
        arguments={"query": "retrieval-augmented generation"},
        raw_output=raw_output,
    )
    assert processed.papers[0].source.title == "Retrieval-Augmented Generation Benchmarks"
    assert processed.papers[0].rank == 1
    assert processed.papers[0].relevance_score > processed.papers[1].relevance_score

