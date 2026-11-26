"""Unit tests for AnalysisAgent."""

import json

import pytest

from app.agents.analysis_agent import AnalysisAgent
from app.schemas.research import ResearchSource


class _MockAnalysisLLM:
    def __init__(self, payload: dict, should_fail: bool = False) -> None:
        self._payload = payload
        self._should_fail = should_fail

    async def generate_structured_response(self, **kwargs) -> dict:
        if self._should_fail:
            raise RuntimeError("LLM unavailable")
        return {
            "model": "mock-qwen3:1.7b",
            "content": json.dumps(self._payload),
            "structured_output": self._payload,
        }


@pytest.mark.anyio
async def test_analysis_agent_separates_facts_interpretations_and_filters_fake_urls():
    sources = [
        ResearchSource(
            source_type="arxiv",
            title="Study A",
            url="http://arxiv.org/abs/2401.00001",
            abstract="Method X achieved 85% accuracy on Benchmark B.",
            published_date="2024-01-01",
        ),
        ResearchSource(
            source_type="web",
            title="Blog B",
            url="https://example.org/blog-b",
            snippet="Method X struggled under high latency constraints.",
            published_date="2024-06-01",
        ),
    ]

    llm_payload = {
        "common_findings": ["Method X was evaluated on real benchmarks."],
        "conflicting_findings": ["Study A reports 85% accuracy whereas Blog B notes latency struggles."],
        "verified_facts": [
            {
                "statement": "Method X achieved 85% accuracy on Benchmark B.",
                "source_urls": ["http://arxiv.org/abs/2401.00001"],
                "source_titles": [],
            },
            {
                "statement": "Hallucinated claim referencing nonexistent URL.",
                "source_urls": ["https://fabricated.invalid/paper"],
                "source_titles": ["Fake"],
            },
        ],
        "interpretations": [
            {
                "interpretation": "Method X may trade throughput for accuracy.",
                "basis": "Accuracy vs latency observations across Study A and Blog B.",
            }
        ],
        "missing_information": ["Long-term memory footprint measurements are missing."],
        "conclusions": [
            {
                "conclusion": "Method X is accurate but needs latency tuning before production.",
                "supporting_source_urls": [
                    "http://arxiv.org/abs/2401.00001",
                    "https://fabricated.invalid/extra",
                ],
            }
        ],
        "key_findings": [],
        "themes": ["Accuracy vs Latency"],
        "gaps_or_limitations": [],
        "source_count_analyzed": 99,
    }

    agent = AnalysisAgent(_MockAnalysisLLM(llm_payload))
    analysis, llm_calls = await agent.analyze(
        question="How does Method X perform?",
        sources=sources,
        errors=[],
    )

    assert llm_calls == 1
    assert analysis.source_count_analyzed == 2
    assert len(analysis.verified_facts) == 1
    assert analysis.verified_facts[0].source_titles == ["Study A"]
    assert len(analysis.interpretations) == 1
    assert analysis.conflicting_findings
    assert analysis.missing_information == ["Long-term memory footprint measurements are missing."]
    assert analysis.conclusions[0].supporting_source_urls == ["http://arxiv.org/abs/2401.00001"]


@pytest.mark.anyio
async def test_analysis_agent_handles_empty_sources_without_calling_llm():
    agent = AnalysisAgent(_MockAnalysisLLM({}, should_fail=True))
    analysis, llm_calls = await agent.analyze(
        question="Any topic",
        sources=[],
        errors=["arXiv failed"],
    )

    assert llm_calls == 0
    assert analysis.source_count_analyzed == 0
    assert analysis.verified_facts == []
    assert "No external sources were retrieved" in analysis.missing_information[0]

