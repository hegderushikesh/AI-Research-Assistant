"""Endpoints for external research APIs and orchestrated multi-agent research runs."""

import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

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
    ResearchSearchResult,
    SemanticScholarSearchRequest,
    TavilySearchRequest,
)
from app.schemas.research_state import (
    ResearchPlanUpdateRequest,
    ResearchRunApproveRequest,
    ResearchRunCancelRequest,
    ResearchRunCreateRequest,
    ResearchRunSummary,
    ResearchState,
)
from app.services.arxiv_service import ArxivService, get_arxiv_service
from app.services.crossref_service import CrossrefService, get_crossref_service
from app.services.llm_service import LLMServiceError, OllamaLLMService, get_llm_service
from app.services.research_http import ResearchAPIError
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
) -> AgentOrchestrator:
    """Provide an AgentOrchestrator sharing persistent in-memory run state."""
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
        )
    return _ORCHESTRATOR_SINGLETON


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
    "/runs",
    response_model=list[ResearchRunSummary],
    summary="List recent research runs",
)
def list_research_runs(
    limit: int = 25,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
) -> list[ResearchRunSummary]:
    """Return recent research sessions ordered by most recently updated."""
    return [
        ResearchRunSummary(
            research_id=state.research_id,
            original_question=state.original_question,
            current_execution_status=state.current_execution_status,
            tasks_count=len(state.research_plan.tasks) if state.research_plan else 0,
            sources_count=len(state.sources),
            duration_ms=state.duration_ms,
            created_at=state.created_at,
            updated_at=state.updated_at,
        )
        for state in orchestrator.list_states(limit=limit)
    ]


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


@router.get(
    "/runs/{research_id}",
    response_model=ResearchState,
    summary="Get shared ResearchState and progress updates",
)
def get_research_run(
    research_id: str,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
) -> ResearchState:
    """Fetch current ResearchState for polling by the frontend."""
    try:
        return orchestrator.get_state(research_id)
    except ResearchRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch(
    "/runs/{research_id}/plan",
    response_model=ResearchState,
    summary="Edit a research plan prior to approval",
)
async def update_research_plan(
    research_id: str,
    request: ResearchPlanUpdateRequest,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
) -> ResearchState:
    """Validate and save edits to an awaiting ResearchPlan."""
    try:
        return await orchestrator.update_plan(research_id, request.plan)
    except ResearchRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResearchRunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except PlanValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/runs/{research_id}/approve",
    response_model=ResearchState,
    summary="Approve plan and execute multi-agent research workflow",
)
async def approve_research_run(
    research_id: str,
    request: ResearchRunApproveRequest | None = None,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
) -> ResearchState:
    """Approve an awaiting plan and trigger coordinated task execution, analysis, and report."""
    body = request or ResearchRunApproveRequest()
    try:
        return await orchestrator.approve_and_execute(
            research_id,
            background=body.background,
        )
    except ResearchRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResearchRunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post(
    "/runs/{research_id}/cancel",
    response_model=ResearchState,
    summary="Cancel a pending or running research workflow",
)
async def cancel_research_run(
    research_id: str,
    request: ResearchRunCancelRequest | None = None,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
) -> ResearchState:
    """Cancel an awaiting or active research run."""
    try:
        return await orchestrator.cancel_research(
            research_id,
            note=request.note if request else None,
        )
    except ResearchRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ResearchRunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get(
    "/runs/{research_id}/stream",
    summary="Stream live ProgressUpdate events via SSE",
)
async def stream_research_progress(
    research_id: str,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
):
    """Stream existing and live ProgressUpdate events for a research run."""
    try:
        state = orchestrator.get_state(research_id)
        queue = orchestrator.subscribe(research_id)
    except ResearchRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    async def event_stream():
        try:
            for existing in list(state.progress_events):
                yield f"data: {json.dumps(existing.model_dump(mode='json'))}\n\n"
            if state.current_execution_status in {"completed", "failed", "cancelled"}:
                return
            while True:
                update = await queue.get()
                if update is None:
                    break
                yield f"data: {json.dumps(update.model_dump(mode='json'))}\n\n"
        finally:
            orchestrator.unsubscribe(research_id, queue)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
