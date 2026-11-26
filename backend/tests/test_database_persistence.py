"""Tests for SQLite persistence, SQLAlchemy models, Alembic migrations, and API integration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, event, inspect, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from app.agents.orchestrator import AgentOrchestrator
from app.api.research import get_agent_orchestrator
from app.main import app
from app.models.research import (
    ResearchReport as ResearchReportModel,
    ResearchSession as ResearchSessionModel,
    ResearchSource as ResearchSourceModel,
    ResearchTask as ResearchTaskModel,
)
from app.schemas.plan import ResearchPlan, ResearchTask
from app.schemas.research import ResearchSource
from app.schemas.research_state import (
    ProgressUpdate,
    ReportSection,
    ResearchAnalysis,
    ResearchReport,
    ResearchState,
    SourceReference,
    TaskExecutionRecord,
)
from app.services.research_repository import (
    DatabasePersistenceError,
    ResearchRepository,
    get_research_repository,
)
from app.tools import ToolRegistry


def _make_sqlite_repository(db_path: Path) -> tuple[ResearchRepository, sessionmaker]:
    """Run Alembic migrations against an isolated SQLite file and return repository + SessionLocal."""
    db_url = f"sqlite:///{db_path.as_posix()}"
    backend_dir = Path(__file__).resolve().parents[1]
    alembic_cfg = AlembicConfig(str(backend_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    engine = create_engine(db_url, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _conn_record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return ResearchRepository(session_factory=session_factory), session_factory


def _sample_state(
    research_id: str = "res_db_001",
    *,
    question: str = "Compare transformer attention variants for long context",
    status: str = "completed",
    updated_at: datetime | None = None,
) -> ResearchState:
    now = updated_at or datetime.now(timezone.utc)
    plan = ResearchPlan(
        research_goal="Compare sparse and flash attention variants.",
        complexity="medium",
        tasks=[
            ResearchTask(
                task_id="task_1",
                description="Search recent FlashAttention papers on arXiv",
                tool="arxiv_search",
                priority=1,
                depends_on=[],
                status="completed",
            ),
            ResearchTask(
                task_id="task_2",
                description="Search web benchmarks on long context models",
                tool="web_search",
                priority=2,
                depends_on=["task_1"],
                status="completed",
            ),
        ],
    )
    sources = [
        ResearchSource(
            source_type="arxiv",
            title="FlashAttention-2: Faster Attention with Better Parallelism",
            url="https://arxiv.org/abs/2307.08691",
            snippet="Work partitioning improvements for GPU attention kernels.",
            abstract="Full abstract text for FlashAttention-2.",
            authors=["Tri Dao"],
            published_date="2023-07-17",
            arxiv_id="2307.08691v1",
            doi="10.48550/arXiv.2307.08691",
            citation_count=450,
            metadata={"categories": ["cs.LG"]},
        ),
        ResearchSource(
            source_type="web",
            title="Long-Context Inference Benchmarks 2025",
            url="https://example.org/benchmarks/long-context",
            snippet="Benchmark comparison across 128k context windows.",
            published_date="2025-01-10",
            score=0.92,
        ),
    ]
    task_results = {
        "task_1": TaskExecutionRecord(
            task_id="task_1",
            agent_name="academic_research_agent",
            tool="arxiv_search",
            status="completed",
            attempts=1,
            arguments={"query": "FlashAttention"},
            output={"count": 1},
            sources_count=1,
            started_at=now - timedelta(seconds=5),
            completed_at=now - timedelta(seconds=3),
            duration_ms=2000.0,
        ),
        "task_2": TaskExecutionRecord(
            task_id="task_2",
            agent_name="web_research_agent",
            tool="web_search",
            status="completed",
            attempts=1,
            arguments={"query": "long context inference benchmark"},
            output={"count": 1},
            sources_count=1,
            started_at=now - timedelta(seconds=3),
            completed_at=now - timedelta(seconds=1),
            duration_ms=1800.0,
        ),
    }
    analysis = ResearchAnalysis(
        common_findings=["IO-aware tiling reduces HBM memory reads."],
        key_findings=["FlashAttention-2 improves occupancy on modern GPUs."],
        source_count_analyzed=2,
    )
    report = ResearchReport(
        title="Long-Context Attention Comparison",
        executive_summary="IO-aware attention kernels enable longer context inference.",
        objectives=["Evaluate memory and latency characteristics."],
        methodology=["Searched arXiv and web sources cleanly."],
        sections=[
            ReportSection(
                heading="Detailed Findings",
                content="Tiling avoids materializing the quadratic attention matrix.",
                citations=[1],
            )
        ],
        comparisons=["FlashAttention-2 outperforms standard attention at 32k+ tokens."],
        analysis_summary="Convergent evidence across sources.",
        limitations=["Hardware specific to Hopper/Ampere GPUs."],
        conclusion="Use tiled attention kernels for long contexts.",
        references=[
            SourceReference(
                index=1,
                title=sources[0].title,
                source_type=sources[0].source_type,
                authors=sources[0].authors,
                published_date=sources[0].published_date,
                doi=sources[0].doi,
                url=sources[0].url,
            )
        ],
        citations=[sources[0].url or ""],
        markdown="# Long-Context Attention Comparison\n\nSummary.",
    )
    events = [
        ProgressUpdate(
            event_id=1,
            event="research_completed",
            research_id=research_id,
            status="completed",
            message="Research completed",
            completed_tasks=2,
            total_tasks=2,
            progress_percent=100.0,
        )
    ]
    return ResearchState(
        research_id=research_id,
        original_question=question,
        research_plan=plan,
        current_execution_status=status,  # type: ignore[arg-type]
        task_results=task_results,
        sources=sources,
        analysis=analysis,
        final_report=report,
        errors=[],
        progress_events=events,
        total_tool_calls=2,
        total_llm_iterations=3,
        duration_ms=3800.0,
        created_at=now - timedelta(seconds=10),
        updated_at=now,
    )


def test_alembic_migration_creates_expected_tables_and_columns(tmp_path: Path) -> None:
    """Alembic head migration should create all 4 tables with expected columns and metadata mapping."""
    db_path = tmp_path / "migrated.db"
    _, session_factory = _make_sqlite_repository(db_path)

    with session_factory() as db:
        inspector = inspect(db.bind)
        tables = set(inspector.get_table_names())
        assert {
            "alembic_version",
            "research_sessions",
            "research_tasks",
            "research_sources",
            "research_reports",
        }.issubset(tables)

        source_cols = {col["name"] for col in inspector.get_columns("research_sources")}
        assert {"id", "research_id", "title", "url", "source_type", "publication_date", "metadata"}.issubset(
            source_cols
        )


def test_orm_models_relationships_and_metadata(tmp_path: Path) -> None:
    """SQLAlchemy models should persist and expose bidirectional relationships cleanly."""
    db_path = tmp_path / "orm.db"
    _, session_factory = _make_sqlite_repository(db_path)

    with session_factory() as db:
        sess = ResearchSessionModel(
            id="res_orm_1",
            research_question="How does RLHF work?",
            status="completed",
            completed_at=datetime.now(timezone.utc),
        )
        sess.tasks.append(
            ResearchTaskModel(
                task_key="task_1",
                description="Search RLHF overview",
                agent_name="web_research_agent",
                tool="web_search",
                status="completed",
                result={"summary": "ok"},
            )
        )
        sess.sources.append(
            ResearchSourceModel(
                dedup_key="url:https://example.org/rlhf",
                title="RLHF Overview",
                url="https://example.org/rlhf",
                source_type="web",
                publication_date="2024-05-01",
                source_metadata={"authors": ["Jane Doe"], "score": 0.9},
            )
        )
        sess.report = ResearchReportModel(
            report_content={"title": "RLHF Report", "executive_summary": "Overview."}
        )
        db.add(sess)
        db.commit()

        loaded = db.execute(
            select(ResearchSessionModel).where(ResearchSessionModel.id == "res_orm_1")
        ).scalar_one()
        assert loaded.completed_at is not None
        assert len(loaded.tasks) == 1
        assert loaded.tasks[0].agent_name == "web_research_agent"
        assert len(loaded.sources) == 1
        assert loaded.sources[0].source_metadata["score"] == 0.9
        assert loaded.report is not None
        assert loaded.report.report_content["title"] == "RLHF Report"


def test_repository_persists_progress_sources_and_report_across_restarts(tmp_path: Path) -> None:
    """Repository should persist incremental progress and reconstruct complete ResearchState."""
    db_path = tmp_path / "repo_roundtrip.db"
    repo, _ = _make_sqlite_repository(db_path)

    # Initial awaiting_approval save without report yet
    initial = _sample_state("res_roundtrip", status="awaiting_approval")
    initial.final_report = None
    initial.analysis = None
    repo.save_state(initial)

    mid = repo.get_session_state("res_roundtrip")
    assert mid is not None
    assert mid.current_execution_status == "awaiting_approval"
    assert mid.final_report is None
    assert len(mid.sources) == 2

    # Completed update with report + higher tool count
    completed = _sample_state("res_roundtrip", status="completed")
    completed.total_tool_calls = 4
    repo.save_state(completed)

    reloaded = repo.get_session_state("res_roundtrip")
    assert reloaded is not None
    assert reloaded.current_execution_status == "completed"
    assert reloaded.total_tool_calls == 4
    assert reloaded.research_plan is not None
    assert len(reloaded.research_plan.tasks) == 2
    assert reloaded.task_results["task_1"].output == {"count": 1}
    assert reloaded.sources[0].doi == "10.48550/arXiv.2307.08691"
    assert reloaded.sources[0].citation_count == 450
    assert reloaded.final_report is not None
    assert reloaded.final_report.title == "Long-Context Attention Comparison"
    assert len(reloaded.progress_events) == 1


def test_duplicate_source_prevention_within_session_and_across_sessions(tmp_path: Path) -> None:
    """Duplicate sources in one session are prevented; identical source in another session is allowed."""
    db_path = tmp_path / "dedup.db"
    repo, session_factory = _make_sqlite_repository(db_path)

    state_a = _sample_state("res_dedup_a")
    state_a.sources = [
        ResearchSource(
            source_type="arxiv",
            title="Original Paper",
            url="https://arxiv.org/abs/2401.12345v1",
            arxiv_id="2401.12345v1",
            doi="10.1000/paper.1",
        )
    ]
    repo.save_state(state_a)

    # Try adding duplicates via arXiv version / PDF URL / DOI / trailing slash
    added = repo.add_sources(
        "res_dedup_a",
        [
            ResearchSource(
                source_type="arxiv",
                title="Original Paper",
                url="https://arxiv.org/pdf/2401.12345v2.pdf",
                arxiv_id="2401.12345v2",
                abstract="Enriched abstract from duplicate record.",
            ),
            ResearchSource(
                source_type="crossref",
                title="Original Paper DOI match",
                url="https://doi.org/10.1000/paper.1",
                doi="10.1000/PAPER.1",
            ),
        ],
    )
    assert added == 0

    with session_factory() as db:
        rows = db.execute(
            select(ResearchSourceModel).where(ResearchSourceModel.research_id == "res_dedup_a")
        ).scalars().all()
        assert len(rows) == 1
        assert rows[0].source_metadata.get("abstract") == "Enriched abstract from duplicate record."

    # DB UniqueConstraint rejects raw duplicate insertion when skip_duplicates=False
    with pytest.raises(DatabasePersistenceError):
        repo.add_sources(
            "res_dedup_a",
            [
                ResearchSource(
                    source_type="arxiv",
                    title="Original Paper",
                    url="https://arxiv.org/abs/2401.12345v1",
                    arxiv_id="2401.12345v1",
                    doi="10.1000/paper.1",
                )
            ],
            skip_duplicates=False,
        )

    # Same source inside a DIFFERENT research session must be allowed cleanly
    state_b = _sample_state("res_dedup_b")
    state_b.sources = state_a.sources
    repo.save_state(state_b)
    reloaded_b = repo.get_session_state("res_dedup_b")
    assert reloaded_b is not None
    assert len(reloaded_b.sources) == 1


def test_delete_session_cascades_tasks_sources_and_report(tmp_path: Path) -> None:
    """Deleting a ResearchSession removes its child tasks, sources, and report via cascade."""
    db_path = tmp_path / "cascade.db"
    repo, session_factory = _make_sqlite_repository(db_path)

    older = _sample_state("res_old", updated_at=datetime.now(timezone.utc) - timedelta(minutes=5))
    newer = _sample_state("res_new", updated_at=datetime.now(timezone.utc))
    repo.save_state(older)
    repo.save_state(newer)

    summaries = repo.list_session_summaries(limit=10)
    assert [s.research_id for s in summaries] == ["res_new", "res_old"]

    assert repo.delete_session("res_old") is True
    assert repo.delete_session("res_old") is False
    assert repo.get_session_state("res_old") is None

    with session_factory() as db:
        assert (
            db.execute(
                select(ResearchTaskModel).where(ResearchTaskModel.research_id == "res_old")
            ).all()
            == []
        )
        assert (
            db.execute(
                select(ResearchSourceModel).where(ResearchSourceModel.research_id == "res_old")
            ).all()
            == []
        )
        assert (
            db.execute(
                select(ResearchReportModel).where(ResearchReportModel.research_id == "res_old")
            ).all()
            == []
        )


def test_database_error_handling_wraps_sqlalchemy_errors() -> None:
    """Repository methods should wrap SQLAlchemy failures in DatabasePersistenceError."""
    bad_session = MagicMock()
    bad_session.execute.side_effect = OperationalError("SELECT 1", {}, Exception("disk I/O error"))

    repo = ResearchRepository(session_factory=lambda: bad_session)
    with pytest.raises(DatabasePersistenceError):
        repo.list_session_summaries()

    with pytest.raises(DatabasePersistenceError):
        repo.get_session_state("res_missing")

    bad_session.rollback.assert_not_called()
    bad_session.close.assert_called()


def test_api_restart_survival_and_delete_endpoint(tmp_path: Path) -> None:
    """FastAPI endpoints retrieve persisted sessions after cache clear and delete sessions."""
    db_path = tmp_path / "api_persistence.db"
    repo, _ = _make_sqlite_repository(db_path)

    saved_state = _sample_state("res_api_001")
    repo.save_state(saved_state)

    # Fresh orchestrator with empty in-memory store simulates server restart.
    empty_orchestrator = AgentOrchestrator(
        llm_service=MagicMock(),
        registry=ToolRegistry(),
        store={},
        on_state_persist=repo.save_state,
    )

    app.dependency_overrides[get_research_repository] = lambda: repo
    app.dependency_overrides[get_agent_orchestrator] = lambda: empty_orchestrator
    try:
        client = TestClient(app)

        history_resp = client.get("/api/research/history")
        assert history_resp.status_code == 200
        history_ids = [item["research_id"] for item in history_resp.json()]
        assert "res_api_001" in history_ids

        detail_resp = client.get("/api/research/res_api_001")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["original_question"] == saved_state.original_question

        progress_resp = client.get("/api/research/res_api_001/progress")
        assert progress_resp.status_code == 200
        assert progress_resp.json()["progress_percent"] == 100.0

        report_resp = client.get("/api/research/res_api_001/report")
        assert report_resp.status_code == 200
        assert report_resp.json()["title"] == "Long-Context Attention Comparison"

        del_resp = client.delete("/api/research/res_api_001")
        assert del_resp.status_code == 200
        assert del_resp.json() == {"research_id": "res_api_001", "deleted": True}

        assert client.get("/api/research/res_api_001").status_code == 404
        assert client.delete("/api/research/res_api_001").status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_agents_do_not_import_sqlalchemy() -> None:
    """Ensure database persistence logic remains strictly decoupled from agent modules."""
    agents_dir = Path(__file__).resolve().parents[1] / "app" / "agents"
    for py_file in agents_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "sqlalchemy" not in content.lower(), f"Found sqlalchemy import in {py_file.name}"
