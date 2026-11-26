"""Endpoints for external research APIs and orchestrated multi-agent research runs."""

import asyncio
import json
import re

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from app.agents.orchestrator import (
    AgentOrchestrator,
    ResearchRunNotFoundError,
    ResearchRunStateError,
)
from app.agents.planning_agent import PlanValidationError
from app.core.config import Settings, get_settings
from app.schemas.research import (
    ArxivSearchRequest,
    CrossrefSearchRequest,
    OpenAlexSearchRequest,
    PubMedSearchRequest,
    ResearchSearchResult,
    SemanticScholarSearchRequest,
    TavilySearchRequest,
)
from app.schemas.research_state import (
    ResearchPlanUpdateRequest,
    ResearchProgressResponse,
    ResearchReport,
    ResearchRunApproveRequest,
    ResearchRunCancelRequest,
    ResearchRunCreateRequest,
    ResearchRunSummary,
    ResearchState,
)
from app.services.arxiv_service import ArxivService, get_arxiv_service
from app.services.crossref_service import CrossrefService, get_crossref_service
from app.services.llm_service import LLMServiceError, OllamaLLMService, get_llm_service
from app.services.openalex_service import OpenAlexService, get_openalex_service
from app.services.pdf_service import PDFReportService, get_pdf_report_service
from app.services.pubmed_service import PubMedService, get_pubmed_service
from app.services.research_http import ResearchAPIError
from app.services.research_repository import (
    DatabasePersistenceError,
    ResearchRepository,
    get_research_repository,
)
from app.services.semantic_scholar_service import (
    SemanticScholarService,
    get_semantic_scholar_service,
)
from app.services.tavily_service import TavilyService, get_tavily_service
from app.tools import ToolRegistry, create_default_tool_registry

router = APIRouter(prefix="/research", tags=["Research APIs & Orchestrator"])

_ORCHESTRATOR_STORE: dict[str, ResearchState] = {}
_ORCHESTRATOR_SINGLETON: AgentOrchestrator | None = None


def get_orchestrator_registry() -> ToolRegistry:
    """Provide the default ToolRegistry for orchestrated research."""
    return create_default_tool_registry()


def get_agent_orchestrator(
    llm_service: OllamaLLMService = Depends(get_llm_service),
    registry: ToolRegistry = Depends(get_orchestrator_registry),
    settings: Settings = Depends(get_settings),
    repository: ResearchRepository = Depends(get_research_repository),
) -> AgentOrchestrator:
    """Provide an AgentOrchestrator backed by SQLite persistence and active cache."""
    global _ORCHESTRATOR_SINGLETON
    if _ORCHESTRATOR_SINGLETON is None:
        _ORCHESTRATOR_SINGLETON = AgentOrchestrator(
            llm_service=llm_service,
            registry=registry,
            max_tasks=settings.planning_max_tasks,
            max_tool_calls=settings.orchestrator_max_tool_calls,
            max_llm_iterations=settings.orchestrator_max_llm_iterations,
            max_task_retries=settings.orchestrator_max_task_retries,
            store=_ORCHESTRATOR_STORE,
            on_state_persist=repository.save_state,
        )
    else:
        _ORCHESTRATOR_SINGLETON.set_persistence_callback(repository.save_state)
    return _ORCHESTRATOR_SINGLETON


def _resolve_research_state(
    research_id: str,
    orchestrator: AgentOrchestrator,
    repository: ResearchRepository,
) -> ResearchState:
    """Resolve ResearchState from memory cache or fall back to SQLite persistence."""
    try:
        return orchestrator.get_state(research_id)
    except ResearchRunNotFoundError as exc:
        try:
            persisted = repository.get_session_state(research_id)
        except DatabasePersistenceError as db_exc:
            raise HTTPException(status_code=500, detail=db_exc.message) from db_exc
        if persisted is None:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return orchestrator.load_state(persisted)


def _raise_http_for_research_error(exc: ResearchAPIError) -> None:
    """Translate domain research API errors into structured HTTP errors."""
    raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post(
    "/tavily",
    response_model=ResearchSearchResult,
    summary="Test Tavily Web Search API",
)
async def search_tavily(
    request: TavilySearchRequest,
    service: TavilyService = Depends(get_tavily_service),
) -> ResearchSearchResult:
    """Run an independent Tavily web search returning normalized ResearchSource items."""
    try:
        return await service.search(
            query=request.query,
            max_results=request.max_results,
            search_depth=request.search_depth,
            topic=request.topic,
            include_published_date=request.include_published_date,
        )
    except ResearchAPIError as exc:
        _raise_http_for_research_error(exc)


@router.post(
    "/arxiv",
    response_model=ResearchSearchResult,
    summary="Test arXiv Paper Search API",
)
async def search_arxiv(
    request: ArxivSearchRequest,
    service: ArxivService = Depends(get_arxiv_service),
) -> ResearchSearchResult:
    """Run an independent arXiv search returning normalized ResearchSource items."""
    try:
        return await service.search(
            query=request.query,
            max_results=request.max_results,
            sort_by=request.sort_by,
        )
    except ResearchAPIError as exc:
        _raise_http_for_research_error(exc)


@router.post(
    "/semantic-scholar",
    response_model=ResearchSearchResult,
    summary="Test Semantic Scholar Paper Search API",
)
async def search_semantic_scholar(
    request: SemanticScholarSearchRequest,
    service: SemanticScholarService = Depends(get_semantic_scholar_service),
) -> ResearchSearchResult:
    """Run an independent Semantic Scholar search returning normalized ResearchSource items."""
    try:
        return await service.search(
            query=request.query,
            limit=request.limit,
            year=request.year,
        )
    except ResearchAPIError as exc:
        _raise_http_for_research_error(exc)


@router.post(
    "/crossref",
    response_model=ResearchSearchResult,
    summary="Test Crossref DOI / Works Search API",
)
async def search_crossref(
    request: CrossrefSearchRequest,
    service: CrossrefService = Depends(get_crossref_service),
) -> ResearchSearchResult:
    """Run an independent Crossref lookup returning normalized ResearchSource items."""
    try:
        return await service.search(
            query=request.query,
            doi=request.doi,
            rows=request.rows,
        )
    except ResearchAPIError as exc:
        _raise_http_for_research_error(exc)


@router.post(
    "/openalex",
    response_model=ResearchSearchResult,
    summary="Test OpenAlex Works Search API",
)
async def search_openalex(
    request: OpenAlexSearchRequest,
    service: OpenAlexService = Depends(get_openalex_service),
) -> ResearchSearchResult:
    """Run an independent OpenAlex search returning normalized ResearchSource items."""
    try:
        return await service.search(
            query=request.query,
            page=request.page,
            per_page=request.per_page,
        )
    except ResearchAPIError as exc:
        _raise_http_for_research_error(exc)


@router.post(
    "/pubmed",
    response_model=ResearchSearchResult,
    summary="Test PubMed E-utilities Search API",
)
async def search_pubmed(
    request: PubMedSearchRequest,
    service: PubMedService = Depends(get_pubmed_service),
) -> ResearchSearchResult:
    """Run an independent PubMed search returning normalized ResearchSource items."""
    try:
        return await service.search(
            query=request.query,
            max_results=request.max_results,
            sort=request.sort,
        )
    except ResearchAPIError as exc:
        _raise_http_for_research_error(exc)


@router.get(
    "/tools",
    summary="List registered tools available for research plans",
)
def list_registered_tools(
    registry: ToolRegistry = Depends(get_orchestrator_registry),
) -> list[dict]:
    """Return model-independent definitions for all registered research tools."""
    return [tool_def.model_dump() for tool_def in registry.get_tool_definitions()]


@router.get(
    "/history",
    response_model=list[ResearchRunSummary],
    summary="Retrieve previous research sessions",
)
@router.get(
    "/runs",
    response_model=list[ResearchRunSummary],
    summary="List recent research runs",
)
def list_research_runs(
    limit: int = 25,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    repository: ResearchRepository = Depends(get_research_repository),
) -> list[ResearchRunSummary]:
    """Return recent research sessions ordered by most recently updated."""
    try:
        persisted = repository.list_session_summaries(limit=limit)
    except DatabasePersistenceError as exc:
        raise HTTPException(status_code=500, detail=exc.message) from exc

    merged: dict[str, ResearchRunSummary] = {item.research_id: item for item in persisted}
    for state in orchestrator.list_states(limit=limit):
        merged[state.research_id] = ResearchRunSummary(
            research_id=state.research_id,
            original_question=state.original_question,
            current_execution_status=state.current_execution_status,
            tasks_count=len(state.research_plan.tasks) if state.research_plan else 0,
            sources_count=len(state.sources),
            duration_ms=state.duration_ms,
            created_at=state.created_at,
            updated_at=state.updated_at,
        )

    ordered = sorted(merged.values(), key=lambda item: item.updated_at, reverse=True)
    return ordered[: max(1, limit)]


@router.post(
    "",
    response_model=ResearchState,
    summary="Create a research session (planning phase, awaits approval)",
)
@router.post(
    "/runs",
    response_model=ResearchState,
    summary="Start a research run (planning phase, awaits user approval)",
)
async def start_research_run(
    request: ResearchRunCreateRequest,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
) -> ResearchState:
    """Generate and validate a ResearchPlan, returning ResearchState awaiting approval."""
    try:
        return await orchestrator.start_research(
            request.question,
            max_tasks=request.max_tasks,
        )
    except LLMServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except PlanValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DatabasePersistenceError as exc:
        raise HTTPException(status_code=500, detail=exc.message) from exc


@router.get(
    "/{research_id}",
    response_model=ResearchState,
    summary="Retrieve research session details",
)
@router.get(
    "/runs/{research_id}",
    response_model=ResearchState,
    summary="Get shared ResearchState and progress updates",
)
def get_research_run(
    research_id: str,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    repository: ResearchRepository = Depends(get_research_repository),
) -> ResearchState:
    """Fetch current ResearchState for polling by the frontend."""
    return _resolve_research_state(research_id, orchestrator, repository)


@router.delete(
    "/{research_id}",
    summary="Delete a research session from history",
)
@router.delete(
    "/runs/{research_id}",
    summary="Delete a research session and its persisted data",
)
def delete_research_run(
    research_id: str,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    repository: ResearchRepository = Depends(get_research_repository),
) -> dict[str, object]:
    """Delete a research session from memory cache and SQLite persistence."""
    existed_in_memory = orchestrator.delete_state(research_id)
    try:
        deleted_in_db = repository.delete_session(research_id)
    except DatabasePersistenceError as exc:
        raise HTTPException(status_code=500, detail=exc.message) from exc

    if not existed_in_memory and not deleted_in_db:
        raise HTTPException(
            status_code=404,
            detail=f"Research run '{research_id}' was not found.",
        )
    return {"research_id": research_id, "deleted": True}


@router.patch(
    "/{research_id}/plan",
    response_model=ResearchState,
    summary="Edit a research plan prior to approval",
)
@router.patch(
    "/runs/{research_id}/plan",
    response_model=ResearchState,
    summary="Edit a research plan prior to approval",
)
async def update_research_plan(
    research_id: str,
    request: ResearchPlanUpdateRequest,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    repository: ResearchRepository = Depends(get_research_repository),
) -> ResearchState:
    """Validate and save edits to an awaiting ResearchPlan."""
    _resolve_research_state(research_id, orchestrator, repository)
    try:
        return await orchestrator.update_plan(research_id, request.plan)
    except ResearchRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResearchRunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except PlanValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DatabasePersistenceError as exc:
        raise HTTPException(status_code=500, detail=exc.message) from exc


@router.post(
    "/{research_id}/approve",
    response_model=ResearchState,
    summary="Approve the research plan and execute workflow",
)
@router.post(
    "/runs/{research_id}/approve",
    response_model=ResearchState,
    summary="Approve plan and execute multi-agent research workflow",
)
async def approve_research_run(
    research_id: str,
    request: ResearchRunApproveRequest | None = None,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    repository: ResearchRepository = Depends(get_research_repository),
) -> ResearchState:
    """Approve an awaiting plan and trigger coordinated task execution, analysis, and report."""
    body = request or ResearchRunApproveRequest()
    _resolve_research_state(research_id, orchestrator, repository)
    try:
        return await orchestrator.approve_and_execute(
            research_id,
            background=body.background,
        )
    except ResearchRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResearchRunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except DatabasePersistenceError as exc:
        raise HTTPException(status_code=500, detail=exc.message) from exc


@router.post(
    "/{research_id}/cancel",
    response_model=ResearchState,
    summary="Cancel research execution",
)
@router.post(
    "/runs/{research_id}/cancel",
    response_model=ResearchState,
    summary="Cancel a pending or running research workflow",
)
async def cancel_research_run(
    research_id: str,
    request: ResearchRunCancelRequest | None = None,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    repository: ResearchRepository = Depends(get_research_repository),
) -> ResearchState:
    """Cancel an awaiting or active research run."""
    _resolve_research_state(research_id, orchestrator, repository)
    try:
        return await orchestrator.cancel_research(
            research_id,
            note=request.note if request else None,
        )
    except ResearchRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResearchRunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except DatabasePersistenceError as exc:
        raise HTTPException(status_code=500, detail=exc.message) from exc


@router.get(
    "/{research_id}/progress",
    response_model=ResearchProgressResponse,
    summary="Retrieve current research execution progress",
)
def get_research_progress(
    research_id: str,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    repository: ResearchRepository = Depends(get_research_repository),
) -> ResearchProgressResponse:
    """Return task progress, active counts, and timeline events."""
    state = _resolve_research_state(research_id, orchestrator, repository)

    total_tasks = len(state.research_plan.tasks) if state.research_plan else 0
    completed_tasks = sum(
        1
        for rec in state.task_results.values()
        if rec.status in {"completed", "failed", "cancelled"}
    )
    latest_event = state.progress_events[-1] if state.progress_events else None
    progress_percent = (
        latest_event.progress_percent
        if latest_event
        else (100.0 if state.current_execution_status == "completed" else 0.0)
    )
    return ResearchProgressResponse(
        research_id=state.research_id,
        current_execution_status=state.current_execution_status,
        completed_tasks=completed_tasks,
        total_tasks=total_tasks,
        progress_percent=progress_percent,
        total_tool_calls=state.total_tool_calls,
        total_llm_iterations=state.total_llm_iterations,
        duration_ms=state.duration_ms,
        task_results=state.task_results,
        errors=state.errors,
        progress_events=state.progress_events,
    )


@router.get(
    "/{research_id}/report",
    response_model=ResearchReport,
    summary="Retrieve the final research report",
)
def get_research_report(
    research_id: str,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    repository: ResearchRepository = Depends(get_research_repository),
) -> ResearchReport:
    """Return the generated final report once available."""
    state = _resolve_research_state(research_id, orchestrator, repository)

    if state.final_report is None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Final report is not ready yet "
                f"(current status: '{state.current_execution_status}')."
            ),
        )
    return state.final_report


@router.get(
    "/{research_id}/report/pdf",
    summary="Download the final research report as a formatted PDF",
    responses={200: {"content": {"application/pdf": {}}}},
)
@router.get(
    "/runs/{research_id}/report/pdf",
    summary="Download the final research report as a formatted PDF",
    responses={200: {"content": {"application/pdf": {}}}},
)
def download_research_report_pdf(
    research_id: str,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    repository: ResearchRepository = Depends(get_research_repository),
    pdf_service: PDFReportService = Depends(get_pdf_report_service),
) -> Response:
    """Render and return the final research report as an attachment PDF."""
    state = _resolve_research_state(research_id, orchestrator, repository)

    if state.final_report is None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Final report PDF is not ready yet "
                f"(current status: '{state.current_execution_status}')."
            ),
        )

    pdf_bytes = pdf_service.build_pdf(state)
    slug = re.sub(r"[^a-z0-9]+", "-", state.final_report.title.lower()).strip("-")
    filename = f"{slug[:60] or research_id}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get(
    "/{research_id}/stream",
    summary="Stream live ProgressUpdate events via SSE",
)
@router.get(
    "/runs/{research_id}/stream",
    summary="Stream live ProgressUpdate events via SSE",
)
async def stream_research_progress(
    research_id: str,
    request: Request,
    last_event_id: int | None = None,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    repository: ResearchRepository = Depends(get_research_repository),
):
    """Stream existing and live ProgressUpdate events via Server-Sent Events."""
    state = _resolve_research_state(research_id, orchestrator, repository)
    queue = orchestrator.subscribe(research_id)

    header_last_id = request.headers.get("last-event-id")
    resume_after = last_event_id if last_event_id is not None else (
        int(header_last_id) if header_last_id and header_last_id.isdigit() else 0
    )

    async def event_stream():
        last_sent_id = resume_after
        try:
            for existing in list(state.progress_events):
                if existing.event_id <= last_sent_id:
                    continue
                last_sent_id = existing.event_id
                yield f"id: {existing.event_id}\ndata: {json.dumps(existing.model_dump(mode='json'))}\n\n"

            if state.current_execution_status in {"completed", "failed", "cancelled"}:
                return

            while True:
                if await request.is_disconnected():
                    break
                try:
                    update = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
                    continue

                if update is None:
                    break
                if update.event_id <= last_sent_id:
                    continue
                last_sent_id = update.event_id
                yield f"id: {update.event_id}\ndata: {json.dumps(update.model_dump(mode='json'))}\n\n"
        finally:
            orchestrator.unsubscribe(research_id, queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
