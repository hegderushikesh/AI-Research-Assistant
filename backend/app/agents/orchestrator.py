"""Multi-agent orchestrator owning research planning, execution, analysis, and reporting."""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
import logging
import time
from typing import Any
import uuid

from app.agents.academic_research_agent import AcademicResearchAgent
from app.agents.analysis_agent import AnalysisAgent
from app.agents.base_research_agent import BaseResearchTaskAgent
from app.agents.planning_agent import PlanningAgent, PlanValidationError
from app.agents.report_agent import ReportGenerationAgent
from app.agents.web_research_agent import WebResearchAgent
from app.schemas.plan import ResearchPlan, ResearchTask
from app.schemas.research import ResearchSource
from app.schemas.research_state import (
    ProgressUpdate,
    ResearchAnalysis,
    ResearchReport,
    ResearchState,
    TaskExecutionRecord,
)
from app.services.deduplication_service import deduplicate_sources
from app.services.llm_service import LLMServiceError, OllamaLLMService
from app.tools.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[ProgressUpdate], Awaitable[None] | None]
StatePersistCallback = Callable[[ResearchState], Awaitable[None] | None]

_TERMINAL_RUN_STATUSES = {"completed", "failed", "cancelled"}
_TRANSIENT_ERROR_MARKERS = (
    "timed out",
    "timeout",
    "rate limit",
    "429",
    "500",
    "502",
    "503",
    "504",
    "network failure",
    "http error",
)


class ResearchRunNotFoundError(KeyError):
    """Raised when a research_id is not present in the orchestrator store."""


class ResearchRunStateError(ValueError):
    """Raised when an invalid lifecycle transition is requested on a ResearchState."""


def _is_transient_error(error_msg: str | None) -> bool:
    """Determine whether a task error is transient and safe to retry."""
    if not error_msg:
        return False
    lowered = error_msg.lower()
    return any(marker in lowered for marker in _TRANSIENT_ERROR_MARKERS)


def _extract_sources_from_tool_output(output: Any) -> list[ResearchSource]:
    """Convert normalized tool output dictionaries back into ResearchSource items."""
    if not isinstance(output, dict):
        return []
    raw_sources = output.get("sources")
    if not isinstance(raw_sources, list):
        return []

    parsed: list[ResearchSource] = []
    for item in raw_sources:
        if isinstance(item, ResearchSource):
            parsed.append(item)
        elif isinstance(item, dict):
            try:
                parsed.append(ResearchSource.model_validate(item))
            except Exception:
                continue
    return parsed


class AgentOrchestrator:
    """Central deterministic orchestrator coordinating all specialist agents."""

    def __init__(
        self,
        llm_service: OllamaLLMService,
        registry: ToolRegistry,
        *,
        planning_agent: PlanningAgent | None = None,
        web_agent: WebResearchAgent | None = None,
        academic_agent: AcademicResearchAgent | None = None,
        analysis_agent: AnalysisAgent | None = None,
        report_agent: ReportGenerationAgent | None = None,
        max_tasks: int = 6,
        max_tool_calls: int = 12,
        max_llm_iterations: int = 12,
        max_task_retries: int = 2,
        retry_backoff_seconds: float = 0.25,
        store: dict[str, ResearchState] | None = None,
        on_state_persist: StatePersistCallback | None = None,
    ) -> None:
        self.llm_service = llm_service
        self.registry = registry
        self.planning_agent = planning_agent or PlanningAgent(
            llm_service=llm_service,
            registry=registry,
            max_tasks=max_tasks,
        )
        self.web_agent = web_agent or WebResearchAgent(llm_service, registry)
        self.academic_agent = academic_agent or AcademicResearchAgent(llm_service, registry)
        self.fallback_task_agent = BaseResearchTaskAgent(llm_service, registry)
        self.analysis_agent = analysis_agent or AnalysisAgent(llm_service)
        self.report_agent = report_agent or ReportGenerationAgent(llm_service)

        self.max_tool_calls = max(1, max_tool_calls)
        self.max_llm_iterations = max(1, max_llm_iterations)
        self.max_task_retries = max(0, max_task_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)

        self._states: dict[str, ResearchState] = store if store is not None else {}
        self._cancel_flags: dict[str, bool] = {}
        self._bg_tasks: dict[str, asyncio.Task[ResearchState]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[ProgressUpdate | None]]] = {}
        self._on_state_persist: StatePersistCallback | None = on_state_persist

    def set_persistence_callback(
        self,
        callback: StatePersistCallback | None,
    ) -> None:
        """Register or replace the state persistence hook without coupling agents to DB."""
        self._on_state_persist = callback

    def load_state(self, state: ResearchState) -> ResearchState:
        """Hydrate a previously persisted ResearchState into the active cache."""
        self._states[state.research_id] = state
        return state

    def delete_state(self, research_id: str) -> bool:
        """Remove a research run from active cache and cancel any running background task."""
        self._cancel_flags[research_id] = True
        bg_task = self._bg_tasks.pop(research_id, None)
        if bg_task and not bg_task.done():
            bg_task.cancel()
        self._subscribers.pop(research_id, None)
        self._cancel_flags.pop(research_id, None)
        return self._states.pop(research_id, None) is not None

    async def _persist_state(self, state: ResearchState) -> None:
        """Invoke the external persistence callback if configured."""
        if self._on_state_persist is None:
            return
        maybe_coro = self._on_state_persist(state)
        if asyncio.iscoroutine(maybe_coro):
            await maybe_coro

    def _select_specialist(self, tool_name: str) -> BaseResearchTaskAgent:
        if self.web_agent.supports_tool(tool_name):
            return self.web_agent
        if self.academic_agent.supports_tool(tool_name):
            return self.academic_agent
        return self.fallback_task_agent

    def get_state(self, research_id: str) -> ResearchState:
        """Retrieve current ResearchState or raise ResearchRunNotFoundError."""
        if research_id not in self._states:
            raise ResearchRunNotFoundError(f"Research run '{research_id}' was not found.")
        return self._states[research_id]

    def list_states(self, limit: int = 50) -> list[ResearchState]:
        """Return research runs ordered from most recently updated to oldest."""
        ordered = sorted(
            self._states.values(),
            key=lambda s: s.updated_at,
            reverse=True,
        )
        return ordered[:limit]

    async def update_plan(
        self,
        research_id: str,
        updated_plan: ResearchPlan,
    ) -> ResearchState:
        """Validate and save user edits to a plan while awaiting approval."""
        state = self.get_state(research_id)
        if state.current_execution_status != "awaiting_approval":
            raise ResearchRunStateError(
                f"Plan can only be edited while 'awaiting_approval' (current: '{state.current_execution_status}')."
            )
        validated = self.planning_agent.validate_plan(updated_plan)
        state.research_plan = validated
        state.task_results = {
            task.task_id: TaskExecutionRecord(
                task_id=task.task_id,
                agent_name=self._select_specialist(task.tool).agent_name,
                tool=task.tool,
                status="pending",
            )
            for task in validated.tasks
        }
        await self._emit_progress(state, "Research plan updated by user.")
        return state

    def subscribe(self, research_id: str) -> asyncio.Queue[ProgressUpdate | None]:
        """Register an async queue to receive live ProgressUpdate events."""
        self.get_state(research_id)
        queue: asyncio.Queue[ProgressUpdate | None] = asyncio.Queue()
        self._subscribers.setdefault(research_id, []).append(queue)
        return queue

    def unsubscribe(self, research_id: str, queue: asyncio.Queue[ProgressUpdate | None]) -> None:
        """Remove a progress subscriber queue."""
        queues = self._subscribers.get(research_id, [])
        if queue in queues:
            queues.remove(queue)

    async def _emit_progress(
        self,
        state: ResearchState,
        message: str,
        *,
        event: str = "progress",
        agent: str | None = None,
        tool: str | None = None,
        task_id: str | None = None,
        task_status: str | None = None,
        sources_added: list[ResearchSource] | None = None,
        findings_summary: list[str] | None = None,
        error: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> ProgressUpdate:
        total_tasks = len(state.research_plan.tasks) if state.research_plan else 0
        completed_tasks = sum(
            1
            for rec in state.task_results.values()
            if rec.status in {"completed", "failed", "cancelled"}
        )
        progress_percent = (
            round((completed_tasks / total_tasks) * 100.0, 1) if total_tasks > 0 else 0.0
        )
        if state.current_execution_status == "completed":
            progress_percent = 100.0

        update = ProgressUpdate(
            event_id=len(state.progress_events) + 1,
            event=event,
            research_id=state.research_id,
            status=state.current_execution_status,
            message=message,
            agent=agent,
            tool=tool,
            task_id=task_id,
            task_status=task_status,  # type: ignore[arg-type]
            completed_tasks=completed_tasks,
            total_tasks=total_tasks,
            progress_percent=progress_percent,
            sources_added=sources_added or [],
            findings_summary=findings_summary or [],
            error=error,
        )
        state.progress_events.append(update)
        state.updated_at = datetime.now(timezone.utc)
        await self._persist_state(state)

        for queue in list(self._subscribers.get(state.research_id, [])):
            await queue.put(update)
            if state.current_execution_status in _TERMINAL_RUN_STATUSES:
                await queue.put(None)

        if on_progress is not None:
            maybe_coro = on_progress(update)
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro

        return update

    def _is_cancelled(self, research_id: str) -> bool:
        return self._cancel_flags.get(research_id, False)

    async def start_research(
        self,
        question: str,
        *,
        max_tasks: int | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> ResearchState:
        """Phase 1: Generate and validate a ResearchPlan, then pause for user approval."""
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Research question must not be empty.")

        research_id = f"res_{uuid.uuid4().hex[:12]}"
        state = ResearchState(
            research_id=research_id,
            original_question=clean_question,
            current_execution_status="planning",
        )
        self._states[research_id] = state
        self._cancel_flags[research_id] = False

        logger.info("Starting research planning: research_id=%s", research_id)
        await self._emit_progress(
            state,
            "Planning research subtasks...",
            event="agent_started",
            agent="planning_agent",
            on_progress=on_progress,
        )

        try:
            plan = await self.planning_agent.create_plan(clean_question, max_tasks=max_tasks)
            state.total_llm_iterations += 1
        except (PlanValidationError, LLMServiceError, Exception) as exc:
            state.current_execution_status = "failed"
            state.errors.append(f"Planning failed: {exc}")
            logger.error("Research planning failed: research_id=%s error=%s", research_id, exc)
            await self._emit_progress(
                state,
                f"Planning failed: {exc}",
                event="error",
                agent="planning_agent",
                error=str(exc),
                on_progress=on_progress,
            )
            raise

        state.research_plan = plan
        for task in plan.tasks:
            specialist = self._select_specialist(task.tool)
            state.task_results[task.task_id] = TaskExecutionRecord(
                task_id=task.task_id,
                agent_name=specialist.agent_name,
                tool=task.tool,
                status="pending",
            )

        if self._is_cancelled(research_id):
            return await self.cancel_research(research_id)

        state.current_execution_status = "awaiting_approval"
        logger.info(
            "Plan ready for user approval: research_id=%s tasks=%d complexity=%s",
            research_id,
            len(plan.tasks),
            plan.complexity,
        )
        await self._emit_progress(
            state,
            "Research plan validated and awaiting user approval.",
            event="plan_ready",
            agent="planning_agent",
            findings_summary=[f"{len(plan.tasks)} task(s) planned ({plan.complexity})"],
            on_progress=on_progress,
        )
        return state

    async def approve_and_execute(
        self,
        research_id: str,
        *,
        background: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> ResearchState:
        """Phase 2: Approve an awaiting plan and execute the orchestrated pipeline."""
        state = self.get_state(research_id)
        if state.current_execution_status == "cancelled":
            raise ResearchRunStateError(f"Cannot approve cancelled research '{research_id}'.")
        if state.current_execution_status != "awaiting_approval":
            raise ResearchRunStateError(
                f"Research '{research_id}' is in '{state.current_execution_status}' state, "
                "not 'awaiting_approval'."
            )
        if state.research_plan is None:
            raise ResearchRunStateError(f"Research '{research_id}' has no research plan.")

        state.current_execution_status = "approved"
        for task in state.research_plan.tasks:
            if task.status == "pending":
                task.status = "approved"
                state.task_results[task.task_id].status = "approved"

        await self._emit_progress(
            state,
            "Plan approved. Starting research execution...",
            on_progress=on_progress,
        )

        if background:
            bg_task = asyncio.create_task(
                self._execute_workflow(research_id, on_progress=on_progress)
            )
            self._bg_tasks[research_id] = bg_task
            return state

        return await self._execute_workflow(research_id, on_progress=on_progress)

    async def cancel_research(
        self,
        research_id: str,
        *,
        note: str | None = None,
    ) -> ResearchState:
        """Cancel a pending, awaiting, or actively running research workflow."""
        state = self.get_state(research_id)
        if state.current_execution_status in {"completed", "failed"}:
            raise ResearchRunStateError(
                f"Cannot cancel research '{research_id}' after '{state.current_execution_status}'."
            )

        self._cancel_flags[research_id] = True
        state.current_execution_status = "cancelled"
        if note:
            state.errors.append(f"Cancelled: {note}")

        if state.research_plan:
            for task in state.research_plan.tasks:
                if task.status in {"pending", "approved", "running"}:
                    task.status = "cancelled"
                    if task.task_id in state.task_results:
                        state.task_results[task.task_id].status = "cancelled"

        bg_task = self._bg_tasks.get(research_id)
        if bg_task and not bg_task.done():
            bg_task.cancel()

        logger.info("Research cancelled: research_id=%s note=%s", research_id, note)
        await self._emit_progress(
            state,
            "Research cancelled by user.",
            event="research_cancelled",
            error=note,
        )
        return state

    def _add_unique_sources(
        self,
        state: ResearchState,
        new_sources: list[ResearchSource],
    ) -> list[ResearchSource]:
        """Append normalized sources using DOI, arXiv ID, PMID, and URL deduplication."""
        before_count = len(state.sources)
        merged, _ = deduplicate_sources([*state.sources, *new_sources])
        state.sources = merged
        return merged[before_count:]

    async def _execute_single_task(
        self,
        state: ResearchState,
        task: ResearchTask,
        executed_task_ids: set[str],
        on_progress: ProgressCallback | None,
    ) -> None:
        """Execute one task safely with duplicate-guard, budget checks, and transient retries."""
        if task.task_id in executed_task_ids:
            logger.warning("Prevented duplicate execution of task=%s", task.task_id)
            return
        executed_task_ids.add(task.task_id)

        record = state.task_results[task.task_id]
        specialist = self._select_specialist(task.tool)
        task_started = time.perf_counter()

        if self._is_cancelled(state.research_id):
            task.status = "cancelled"
            record.status = "cancelled"
            return

        task.status = "running"
        record.status = "running"
        record.started_at = datetime.now(timezone.utc)
        await self._emit_progress(
            state,
            f"Running {task.task_id} via {specialist.agent_name} ({task.tool})...",
            event="agent_started",
            agent=specialist.agent_name,
            tool=task.tool,
            task_id=task.task_id,
            task_status="running",
            on_progress=on_progress,
        )

        dependency_context = {
            dep_id: state.task_results[dep_id].output
            for dep_id in task.depends_on
            if dep_id in state.task_results and state.task_results[dep_id].status == "completed"
        }

        use_llm_for_args = state.total_llm_iterations < self.max_llm_iterations
        arguments, llm_calls = await specialist.prepare_arguments(
            task=task,
            original_question=state.original_question,
            dependency_context=dependency_context,
            use_llm=use_llm_for_args,
        )
        state.total_llm_iterations += llm_calls
        record.arguments = arguments

        last_error: str | None = None
        for attempt in range(1, self.max_task_retries + 2):
            if self._is_cancelled(state.research_id):
                task.status = "cancelled"
                record.status = "cancelled"
                record.completed_at = datetime.now(timezone.utc)
                record.duration_ms = round((time.perf_counter() - task_started) * 1000, 2)
                return

            if state.total_tool_calls >= self.max_tool_calls:
                last_error = f"Tool call limit reached (max_tool_calls={self.max_tool_calls})."
                logger.warning("Task %s halted: %s", task.task_id, last_error)
                break

            state.total_tool_calls += 1
            record.attempts = attempt
            await self._emit_progress(
                state,
                f"Calling tool '{task.tool}' (attempt {attempt})...",
                event="tool_called",
                agent=specialist.agent_name,
                tool=task.tool,
                task_id=task.task_id,
                task_status="running",
                on_progress=on_progress,
            )

            result = await specialist.execute_task(task, arguments)
            if result.success:
                fallback_notice = (
                    result.data.get("notice")
                    if isinstance(result.data, dict) and result.data.get("available") is False
                    else None
                )
                if fallback_notice and fallback_notice not in state.errors:
                    state.errors.append(fallback_notice)

                if isinstance(specialist, WebResearchAgent):
                    web_result, extra_llm = await specialist.process_task_result(
                        task=task,
                        arguments=arguments,
                        raw_output=result.data,
                        use_llm=state.total_llm_iterations < self.max_llm_iterations,
                    )
                    state.total_llm_iterations += extra_llm
                    extracted = web_result.sources
                    stored_output = web_result.model_dump()
                    summary_lines = [f.claim[:140] for f in web_result.findings[:3]]
                elif isinstance(specialist, AcademicResearchAgent):
                    acad_result = specialist.process_task_result(
                        task=task,
                        original_question=state.original_question,
                        arguments=arguments,
                        raw_output=result.data,
                    )
                    extracted = acad_result.sources
                    stored_output = acad_result.model_dump()
                    summary_lines = [p.source.title for p in acad_result.papers[:3]]
                else:
                    extracted = _extract_sources_from_tool_output(result.data)
                    stored_output = result.data
                    summary_lines = [s.title for s in extracted[:3]]

                added_sources = self._add_unique_sources(state, extracted)
                task.status = "completed"
                record.status = "completed"
                record.output = stored_output
                record.sources_count = len(extracted)
                record.completed_at = datetime.now(timezone.utc)
                record.duration_ms = round((time.perf_counter() - task_started) * 1000, 2)
                logger.info(
                    "Task completed: research_id=%s task_id=%s tool=%s sources=%d duration_ms=%.2f",
                    state.research_id,
                    task.task_id,
                    task.tool,
                    record.sources_count,
                    record.duration_ms,
                )
                await self._emit_progress(
                    state,
                    f"Completed {task.task_id} ({record.sources_count} source(s)).",
                    event="task_completed",
                    agent=specialist.agent_name,
                    tool=task.tool,
                    task_id=task.task_id,
                    task_status="completed",
                    sources_added=added_sources,
                    findings_summary=summary_lines,
                    on_progress=on_progress,
                )
                return

            last_error = result.error or f"Tool '{task.tool}' failed."
            if attempt <= self.max_task_retries and _is_transient_error(last_error):
                delay = self.retry_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Transient error on %s (attempt %d/%d): %s; retrying in %.2fs",
                    task.task_id,
                    attempt,
                    self.max_task_retries + 1,
                    last_error,
                    delay,
                )
                if delay > 0:
                    await asyncio.sleep(delay)
                continue
            break

        task.status = "failed"
        record.status = "failed"
        record.error = last_error
        record.completed_at = datetime.now(timezone.utc)
        record.duration_ms = round((time.perf_counter() - task_started) * 1000, 2)
        state.errors.append(f"{task.task_id} ({task.tool}): {last_error}")
        logger.error(
            "Task failed: research_id=%s task_id=%s error=%s",
            state.research_id,
            task.task_id,
            last_error,
        )
        await self._emit_progress(
            state,
            f"Task {task.task_id} failed: {last_error}",
            event="error",
            agent=specialist.agent_name,
            tool=task.tool,
            task_id=task.task_id,
            task_status="failed",
            error=last_error,
            on_progress=on_progress,
        )

    async def _execute_workflow(
        self,
        research_id: str,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> ResearchState:
        """Execute DAG tasks, analyze evidence, and generate the final report."""
        state = self.get_state(research_id)
        plan: ResearchPlan = state.research_plan  # type: ignore[assignment]
        workflow_started = time.perf_counter()
        executed_task_ids: set[str] = set()

        try:
            state.current_execution_status = "running"
            await self._emit_progress(
                state,
                f"Executing {len(plan.tasks)} planned task(s)...",
                event="research_started",
                on_progress=on_progress,
            )

            tasks_by_id = {task.task_id: task for task in plan.tasks}
            while True:
                if self._is_cancelled(research_id):
                    break

                # Mark tasks blocked by failed/cancelled dependencies as failed without crashing.
                for task in plan.tasks:
                    if task.status not in {"pending", "approved"}:
                        continue
                    failed_deps = [
                        dep_id
                        for dep_id in task.depends_on
                        if tasks_by_id[dep_id].status in {"failed", "cancelled"}
                    ]
                    if failed_deps:
                        executed_task_ids.add(task.task_id)
                        msg = f"Skipped because dependency {failed_deps} failed or was cancelled."
                        task.status = "failed"
                        rec = state.task_results[task.task_id]
                        rec.status = "failed"
                        rec.error = msg
                        state.errors.append(f"{task.task_id}: {msg}")
                        await self._emit_progress(
                            state,
                            f"Skipped {task.task_id} due to failed dependency.",
                            task_id=task.task_id,
                            task_status="failed",
                            on_progress=on_progress,
                        )

                ready_tasks = sorted(
                    [
                        task
                        for task in plan.tasks
                        if task.status in {"pending", "approved"}
                        and task.task_id not in executed_task_ids
                        and all(tasks_by_id[dep].status == "completed" for dep in task.depends_on)
                    ],
                    key=lambda t: t.priority,
                )

                if not ready_tasks:
                    remaining = [
                        t.task_id for t in plan.tasks if t.status in {"pending", "approved"}
                    ]
                    if remaining:
                        state.errors.append(f"Unresolvable task dependencies for: {remaining}")
                    break

                await asyncio.gather(
                    *(
                        self._execute_single_task(state, task, executed_task_ids, on_progress)
                        for task in ready_tasks
                    )
                )

            if self._is_cancelled(research_id):
                state.current_execution_status = "cancelled"
                state.duration_ms = round((time.perf_counter() - workflow_started) * 1000, 2)
                state.updated_at = datetime.now(timezone.utc)
                await self._persist_state(state)
                return state

            # Analyze collected evidence (bounded 1-step call within LLM budget).
            state.current_execution_status = "analyzing"
            await self._emit_progress(
                state,
                f"Analyzing {len(state.sources)} collected source(s)...",
                event="agent_started",
                agent="analysis_agent",
                on_progress=on_progress,
            )
            if state.total_llm_iterations < self.max_llm_iterations:
                analysis, llm_calls = await self.analysis_agent.analyze(
                    question=state.original_question,
                    sources=state.sources,
                    errors=state.errors,
                )
                state.total_llm_iterations += llm_calls
            else:
                analysis = ResearchAnalysis(
                    key_findings=[
                        f"Collected {len(state.sources)} source(s); LLM iteration limit reached."
                    ],
                    themes=[],
                    gaps_or_limitations=["Skipped LLM analysis due to max_llm_iterations budget."],
                    source_count_analyzed=len(state.sources),
                )
            state.analysis = analysis
            await self._emit_progress(
                state,
                f"Evidence analysis complete ({analysis.source_count_analyzed} source(s)).",
                event="agent_completed",
                agent="analysis_agent",
                findings_summary=(analysis.common_findings or analysis.key_findings)[:3],
                on_progress=on_progress,
            )

            if self._is_cancelled(research_id):
                state.current_execution_status = "cancelled"
                state.duration_ms = round((time.perf_counter() - workflow_started) * 1000, 2)
                state.updated_at = datetime.now(timezone.utc)
                await self._persist_state(state)
                return state

            # Generate final report (bounded 1-step call within LLM budget).
            state.current_execution_status = "generating_report"
            await self._emit_progress(
                state,
                "Generating grounded final research report...",
                event="report_generation_started",
                agent="report_generation_agent",
                on_progress=on_progress,
            )
            if state.total_llm_iterations < self.max_llm_iterations:
                report, llm_calls = await self.report_agent.generate_report(
                    question=state.original_question,
                    plan=state.research_plan,
                    analysis=state.analysis,
                    sources=state.sources,
                    errors=state.errors,
                )
                state.total_llm_iterations += llm_calls
            else:
                references, citations = self.report_agent._build_references(state.sources)
                report = ResearchReport(
                    title=f"Research Report: {state.original_question[:80]}",
                    executive_summary=(
                        f"Collected {len(state.sources)} source(s) before reaching "
                        f"max_llm_iterations={self.max_llm_iterations}."
                    ),
                    references=references,
                    sections=[],
                    citations=citations,
                )
                report.markdown = self.report_agent._render_markdown(report)
            state.final_report = report

            if self._is_cancelled(research_id):
                state.current_execution_status = "cancelled"
                terminal_event = "research_cancelled"
            elif not state.sources and all(
                rec.status == "failed" for rec in state.task_results.values()
            ):
                state.current_execution_status = "failed"
                terminal_event = "research_failed"
            else:
                state.current_execution_status = "completed"
                terminal_event = "research_completed"

            state.duration_ms = round((time.perf_counter() - workflow_started) * 1000, 2)
            logger.info(
                "Research finished: research_id=%s status=%s sources=%d duration_ms=%.2f",
                research_id,
                state.current_execution_status,
                len(state.sources),
                state.duration_ms,
            )
            await self._emit_progress(
                state,
                f"Research {state.current_execution_status} in {state.duration_ms} ms.",
                event=terminal_event,
                agent="report_generation_agent",
                findings_summary=[report.title],
                on_progress=on_progress,
            )
            return state
        except asyncio.CancelledError:
            state.current_execution_status = "cancelled"
            state.duration_ms = round((time.perf_counter() - workflow_started) * 1000, 2)
            state.updated_at = datetime.now(timezone.utc)
            try:
                await self._persist_state(state)
            except Exception as persist_exc:
                logger.warning("Failed persisting cancelled state research_id=%s: %s", research_id, persist_exc)
            logger.info("Background research task cancelled: research_id=%s", research_id)
            raise
