"""SQLite persistence repository for research sessions, tasks, sources, and reports."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
import logging
from typing import Any

from fastapi.encoders import jsonable_encoder
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.database.session import SessionLocal
from app.models.research import (
    ResearchReport as ResearchReportModel,
    ResearchSession as ResearchSessionModel,
    ResearchSource as ResearchSourceModel,
    ResearchTask as ResearchTaskModel,
)
from app.schemas.plan import ResearchPlan
from app.schemas.research import ResearchSource as ResearchSourceSchema
from app.schemas.research_state import (
    ProgressUpdate,
    ResearchAnalysis,
    ResearchReport as ResearchReportSchema,
    ResearchRunSummary,
    ResearchState,
    TaskExecutionRecord,
)
from app.services.deduplication_service import _source_keys

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


class DatabasePersistenceError(Exception):
    """Raised when reading from or writing to SQLite fails."""

    def __init__(self, message: str, cause: Exception | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.cause = cause


def _ensure_utc(dt: datetime | None) -> datetime | None:
    """Attach UTC timezone to naive datetimes returned by SQLite."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _canonical_source_dedup_key(source: ResearchSourceSchema) -> str:
    """Compute a deterministic canonical key capped to column length for a source."""
    candidates = _source_keys(source)
    if candidates:
        primary = candidates[0]
    else:
        payload = json.dumps(
            {
                "source_type": source.source_type,
                "title": source.title,
                "url": source.url,
            },
            sort_keys=True,
        )
        primary = f"hash:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"

    if len(primary) > 500:
        return f"hash:{hashlib.sha256(primary.encode('utf-8')).hexdigest()}"
    return primary


def _source_all_lookup_keys(source: ResearchSourceSchema) -> list[str]:
    """Return bounded lookup keys across DOI, arXiv, PMID, URL, and title."""
    keys: list[str] = []
    for raw_key in _source_keys(source):
        bounded = (
            raw_key
            if len(raw_key) <= 500
            else f"hash:{hashlib.sha256(raw_key.encode('utf-8')).hexdigest()}"
        )
        keys.append(bounded)
    if not keys:
        keys.append(_canonical_source_dedup_key(source))
    return keys


def _to_json_safe(value: Any) -> Any:
    """Convert arbitrary nested task output structures into JSON-serializable data."""
    if value is None:
        return None
    return jsonable_encoder(value)


def _source_from_row(row: ResearchSourceModel) -> ResearchSourceSchema:
    """Reconstruct a normalized ResearchSource Pydantic schema from an ORM row."""
    raw_meta = dict(row.source_metadata or {})
    raw_meta.setdefault("title", row.title)
    if row.url is not None and not raw_meta.get("url"):
        raw_meta["url"] = row.url
    raw_meta.setdefault("source_type", row.source_type)
    if row.publication_date is not None and not raw_meta.get("published_date"):
        raw_meta["published_date"] = row.publication_date
    return ResearchSourceSchema.model_validate(raw_meta)


class ResearchRepository:
    """Encapsulates all SQLAlchemy database operations separately from agent logic."""

    def __init__(self, session_factory: Callable[[], Session] = SessionLocal) -> None:
        self._session_factory = session_factory

    def save_state(self, state: ResearchState) -> None:
        """Persist or update a full ResearchState (session, tasks, sources, report)."""
        db = self._session_factory()
        try:
            session_row = db.execute(
                select(ResearchSessionModel)
                .options(
                    selectinload(ResearchSessionModel.tasks),
                    selectinload(ResearchSessionModel.sources),
                    selectinload(ResearchSessionModel.report),
                )
                .where(ResearchSessionModel.id == state.research_id)
            ).scalar_one_or_none()

            is_terminal = state.current_execution_status in _TERMINAL_STATUSES
            completed_at = (
                (session_row.completed_at if session_row and session_row.completed_at else state.updated_at)
                if is_terminal
                else None
            )

            plan_payload = state.research_plan.model_dump(mode="json") if state.research_plan else None
            analysis_payload = state.analysis.model_dump(mode="json") if state.analysis else None
            events_payload = [evt.model_dump(mode="json") for evt in state.progress_events]

            if session_row is None:
                session_row = ResearchSessionModel(
                    id=state.research_id,
                    research_question=state.original_question,
                    status=state.current_execution_status,
                    plan_json=plan_payload,
                    analysis_json=analysis_payload,
                    errors_json=list(state.errors),
                    progress_events_json=events_payload,
                    total_tool_calls=state.total_tool_calls,
                    total_llm_iterations=state.total_llm_iterations,
                    duration_ms=state.duration_ms,
                    created_at=state.created_at,
                    updated_at=state.updated_at,
                    completed_at=completed_at,
                )
                db.add(session_row)
            else:
                session_row.research_question = state.original_question
                session_row.status = state.current_execution_status
                session_row.plan_json = plan_payload
                session_row.analysis_json = analysis_payload
                session_row.errors_json = list(state.errors)
                session_row.progress_events_json = events_payload
                session_row.total_tool_calls = state.total_tool_calls
                session_row.total_llm_iterations = state.total_llm_iterations
                session_row.duration_ms = state.duration_ms
                session_row.updated_at = state.updated_at
                session_row.completed_at = completed_at

            self._sync_tasks(session_row, state)
            self._sync_sources(session_row, state.sources)

            if state.final_report is not None:
                report_payload = state.final_report.model_dump(mode="json")
                if session_row.report is None:
                    session_row.report = ResearchReportModel(
                        research_id=state.research_id,
                        report_content=report_payload,
                    )
                else:
                    session_row.report.report_content = report_payload

            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Failed saving research state research_id=%s", state.research_id)
            raise DatabasePersistenceError(
                f"Failed to persist research session '{state.research_id}': {exc}",
                cause=exc,
            ) from exc
        finally:
            db.close()

    def _sync_tasks(self, session_row: ResearchSessionModel, state: ResearchState) -> None:
        """Synchronize ResearchTask ORM rows with the current plan and task records."""
        plan_tasks = {
            task.task_id: task
            for task in (state.research_plan.tasks if state.research_plan else [])
        }
        desired_keys = list(dict.fromkeys([*plan_tasks.keys(), *state.task_results.keys()]))
        existing_by_key = {row.task_key: row for row in session_row.tasks}

        # Remove stale tasks (e.g. removed during user plan edit before execution).
        desired_set = set(desired_keys)
        for existing_row in list(session_row.tasks):
            if existing_row.task_key not in desired_set:
                session_row.tasks.remove(existing_row)

        for task_key in desired_keys:
            plan_task = plan_tasks.get(task_key)
            record = state.task_results.get(task_key)
            row = existing_by_key.get(task_key)

            description = plan_task.description if plan_task else task_key
            agent_name = record.agent_name if record else "research_agent"
            tool = record.tool if record else (plan_task.tool if plan_task else "unknown")
            priority = plan_task.priority if plan_task else 1
            depends_on = list(plan_task.depends_on) if plan_task else []
            status = record.status if record else (plan_task.status if plan_task else "pending")
            attempts = record.attempts if record else 0
            arguments = dict(record.arguments) if record else {}
            result_data = _to_json_safe(record.output) if record and record.output is not None else None
            error = record.error if record else None
            sources_count = record.sources_count if record else 0
            started_at = record.started_at if record else None
            completed_at = record.completed_at if record else None
            duration_ms = record.duration_ms if record else None

            if row is None:
                session_row.tasks.append(
                    ResearchTaskModel(
                        research_id=state.research_id,
                        task_key=task_key,
                        description=description,
                        agent_name=agent_name,
                        tool=tool,
                        priority=priority,
                        depends_on=depends_on,
                        status=status,
                        attempts=attempts,
                        arguments=arguments,
                        result=result_data,
                        error=error,
                        sources_count=sources_count,
                        started_at=started_at,
                        completed_at=completed_at,
                        duration_ms=duration_ms,
                    )
                )
            else:
                row.description = description
                row.agent_name = agent_name
                row.tool = tool
                row.priority = priority
                row.depends_on = depends_on
                row.status = status
                row.attempts = attempts
                row.arguments = arguments
                row.result = result_data
                row.error = error
                row.sources_count = sources_count
                row.started_at = started_at
                row.completed_at = completed_at
                row.duration_ms = duration_ms

    def _sync_sources(
        self,
        session_row: ResearchSessionModel,
        sources: list[ResearchSourceSchema],
    ) -> int:
        """Upsert normalized sources while strictly preventing duplicates in a session."""
        alias_index: dict[str, ResearchSourceModel] = {}
        for row in session_row.sources:
            alias_index[row.dedup_key] = row
            try:
                reconstructed = _source_from_row(row)
                for key in _source_all_lookup_keys(reconstructed):
                    alias_index.setdefault(key, row)
            except Exception:
                continue

        added = 0
        for source in sources:
            lookup_keys = _source_all_lookup_keys(source)
            matched_row = next((alias_index[k] for k in lookup_keys if k in alias_index), None)
            if matched_row is not None:
                # Enrich missing metadata on existing row without creating a duplicate.
                merged_meta = dict(matched_row.source_metadata or {})
                incoming_meta = source.model_dump(mode="json")
                changed = False
                for field, value in incoming_meta.items():
                    if value and not merged_meta.get(field):
                        merged_meta[field] = value
                        changed = True
                if not matched_row.url and source.url:
                    matched_row.url = source.url
                if not matched_row.publication_date and source.published_date:
                    matched_row.publication_date = source.published_date
                if changed:
                    matched_row.source_metadata = merged_meta
                for key in lookup_keys:
                    alias_index.setdefault(key, matched_row)
                continue

            primary_key = _canonical_source_dedup_key(source)
            new_row = ResearchSourceModel(
                research_id=session_row.id,
                dedup_key=primary_key,
                title=source.title,
                url=source.url,
                source_type=source.source_type,
                publication_date=source.published_date,
                source_metadata=source.model_dump(mode="json"),
            )
            session_row.sources.append(new_row)
            for key in lookup_keys:
                alias_index[key] = new_row
            added += 1

        return added

    def add_sources(
        self,
        research_id: str,
        sources: list[ResearchSourceSchema],
        *,
        skip_duplicates: bool = True,
    ) -> int:
        """Persist sources for an existing session with duplicate prevention."""
        db = self._session_factory()
        try:
            session_row = db.execute(
                select(ResearchSessionModel)
                .options(selectinload(ResearchSessionModel.sources))
                .where(ResearchSessionModel.id == research_id)
            ).scalar_one_or_none()
            if session_row is None:
                raise DatabasePersistenceError(f"Research session '{research_id}' not found.")

            if skip_duplicates:
                added = self._sync_sources(session_row, sources)
            else:
                added = 0
                for source in sources:
                    db.add(
                        ResearchSourceModel(
                            research_id=research_id,
                            dedup_key=_canonical_source_dedup_key(source),
                            title=source.title,
                            url=source.url,
                            source_type=source.source_type,
                            publication_date=source.published_date,
                            source_metadata=source.model_dump(mode="json"),
                        )
                    )
                    added += 1

            db.commit()
            return added
        except IntegrityError as exc:
            db.rollback()
            raise DatabasePersistenceError(
                f"Duplicate source constraint violated in session '{research_id}': {exc}",
                cause=exc,
            ) from exc
        except SQLAlchemyError as exc:
            db.rollback()
            raise DatabasePersistenceError(
                f"Database error adding sources to '{research_id}': {exc}",
                cause=exc,
            ) from exc
        finally:
            db.close()

    def get_session_state(self, research_id: str) -> ResearchState | None:
        """Load a full ResearchState from SQLite or return None if missing."""
        db = self._session_factory()
        try:
            row = db.execute(
                select(ResearchSessionModel)
                .options(
                    selectinload(ResearchSessionModel.tasks),
                    selectinload(ResearchSessionModel.sources),
                    selectinload(ResearchSessionModel.report),
                )
                .where(ResearchSessionModel.id == research_id)
            ).scalar_one_or_none()

            if row is None:
                return None

            plan = ResearchPlan.model_validate(row.plan_json) if row.plan_json else None
            analysis = (
                ResearchAnalysis.model_validate(row.analysis_json)
                if row.analysis_json
                else None
            )
            final_report = (
                ResearchReportSchema.model_validate(row.report.report_content)
                if row.report is not None
                else None
            )
            sources = [
                _source_from_row(src_row)
                for src_row in sorted(row.sources, key=lambda item: item.id)
            ]
            task_results = {
                task_row.task_key: TaskExecutionRecord(
                    task_id=task_row.task_key,
                    agent_name=task_row.agent_name,
                    tool=task_row.tool,
                    status=task_row.status,  # type: ignore[arg-type]
                    attempts=task_row.attempts,
                    arguments=dict(task_row.arguments or {}),
                    output=task_row.result,
                    error=task_row.error,
                    sources_count=task_row.sources_count,
                    started_at=_ensure_utc(task_row.started_at),
                    completed_at=_ensure_utc(task_row.completed_at),
                    duration_ms=task_row.duration_ms,
                )
                for task_row in sorted(row.tasks, key=lambda item: (item.priority, item.id))
            }
            progress_events = [
                ProgressUpdate.model_validate(evt)
                for evt in (row.progress_events_json or [])
            ]

            return ResearchState(
                research_id=row.id,
                original_question=row.research_question,
                research_plan=plan,
                current_execution_status=row.status,  # type: ignore[arg-type]
                task_results=task_results,
                sources=sources,
                analysis=analysis,
                final_report=final_report,
                errors=list(row.errors_json or []),
                progress_events=progress_events,
                total_tool_calls=row.total_tool_calls,
                total_llm_iterations=row.total_llm_iterations,
                duration_ms=row.duration_ms,
                created_at=_ensure_utc(row.created_at) or datetime.now(timezone.utc),
                updated_at=_ensure_utc(row.updated_at) or datetime.now(timezone.utc),
            )
        except SQLAlchemyError as exc:
            logger.exception("Failed loading research state research_id=%s", research_id)
            raise DatabasePersistenceError(
                f"Failed to load research session '{research_id}': {exc}",
                cause=exc,
            ) from exc
        finally:
            db.close()

    def list_session_summaries(self, limit: int = 25) -> list[ResearchRunSummary]:
        """Return persisted research sessions ordered by most recently updated."""
        db = self._session_factory()
        try:
            rows = (
                db.execute(
                    select(ResearchSessionModel)
                    .options(
                        selectinload(ResearchSessionModel.tasks),
                        selectinload(ResearchSessionModel.sources),
                    )
                    .order_by(ResearchSessionModel.updated_at.desc())
                    .limit(max(1, limit))
                )
                .scalars()
                .all()
            )
            summaries: list[ResearchRunSummary] = []
            for row in rows:
                plan_tasks_count = (
                    len(row.plan_json.get("tasks", []))
                    if isinstance(row.plan_json, dict)
                    else len(row.tasks)
                )
                summaries.append(
                    ResearchRunSummary(
                        research_id=row.id,
                        original_question=row.research_question,
                        current_execution_status=row.status,  # type: ignore[arg-type]
                        tasks_count=plan_tasks_count,
                        sources_count=len(row.sources),
                        duration_ms=row.duration_ms,
                        created_at=_ensure_utc(row.created_at) or datetime.now(timezone.utc),
                        updated_at=_ensure_utc(row.updated_at) or datetime.now(timezone.utc),
                    )
                )
            return summaries
        except SQLAlchemyError as exc:
            logger.exception("Failed listing research sessions")
            raise DatabasePersistenceError(
                f"Failed to list research sessions: {exc}",
                cause=exc,
            ) from exc
        finally:
            db.close()

    def delete_session(self, research_id: str) -> bool:
        """Delete a research session and cascade-delete tasks, sources, and report."""
        db = self._session_factory()
        try:
            row = db.execute(
                select(ResearchSessionModel).where(ResearchSessionModel.id == research_id)
            ).scalar_one_or_none()
            if row is None:
                return False
            db.delete(row)
            db.commit()
            return True
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Failed deleting research session research_id=%s", research_id)
            raise DatabasePersistenceError(
                f"Failed to delete research session '{research_id}': {exc}",
                cause=exc,
            ) from exc
        finally:
            db.close()


_DEFAULT_REPOSITORY = ResearchRepository(session_factory=SessionLocal)


def get_research_repository() -> ResearchRepository:
    """FastAPI dependency returning the default SQLite ResearchRepository."""
    return _DEFAULT_REPOSITORY
