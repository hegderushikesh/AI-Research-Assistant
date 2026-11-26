"""Endpoints for generating, reviewing, approving, and cancelling research plans."""

from fastapi import APIRouter, Depends, HTTPException

from app.agents.planning_agent import (
    PlanningAgent,
    PlanNotFoundError,
    PlanStateError,
    PlanValidationError,
)
from app.core.config import Settings, get_settings
from app.schemas.plan import (
    PlanCreateRequest,
    PlanReviewActionRequest,
    PlanReviewRecord,
)
from app.services.llm_service import LLMServiceError, OllamaLLMService, get_llm_service
from app.tools import ToolRegistry, create_default_tool_registry

router = APIRouter(prefix="/plans", tags=["Planning Agent"])

_PLAN_STORE: dict[str, PlanReviewRecord] = {}


def get_planning_tool_registry() -> ToolRegistry:
    """Provide registered tools available for planning."""
    return create_default_tool_registry()


def get_planning_agent(
    llm_service: OllamaLLMService = Depends(get_llm_service),
    registry: ToolRegistry = Depends(get_planning_tool_registry),
    settings: Settings = Depends(get_settings),
) -> PlanningAgent:
    """Construct a PlanningAgent wired with configured LLM, registry, and shared store."""
    return PlanningAgent(
        llm_service=llm_service,
        registry=registry,
        max_tasks=settings.planning_max_tasks,
        store=_PLAN_STORE,
    )


@router.post(
    "",
    response_model=PlanReviewRecord,
    summary="Generate a structured research plan for user review",
)
async def create_research_plan(
    request: PlanCreateRequest,
    agent: PlanningAgent = Depends(get_planning_agent),
) -> PlanReviewRecord:
    """Decompose a research question into a validated ResearchPlan pending approval."""
    try:
        return await agent.create_for_review(
            request.question,
            max_tasks=request.max_tasks,
        )
    except LLMServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except PlanValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get(
    "/{plan_id}",
    response_model=PlanReviewRecord,
    summary="Retrieve a research plan for review",
)
def get_research_plan(
    plan_id: str,
    agent: PlanningAgent = Depends(get_planning_agent),
) -> PlanReviewRecord:
    """Fetch a generated research plan and its current approval status."""
    try:
        return agent.get_plan_record(plan_id)
    except PlanNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/{plan_id}/approve",
    response_model=PlanReviewRecord,
    summary="Approve a generated research plan prior to execution",
)
def approve_research_plan(
    plan_id: str,
    body: PlanReviewActionRequest | None = None,
    agent: PlanningAgent = Depends(get_planning_agent),
) -> PlanReviewRecord:
    """Approve a pending research plan."""
    try:
        return agent.approve_plan(plan_id, note=body.note if body else None)
    except PlanNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PlanStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post(
    "/{plan_id}/cancel",
    response_model=PlanReviewRecord,
    summary="Cancel a research plan prior to execution",
)
def cancel_research_plan(
    plan_id: str,
    body: PlanReviewActionRequest | None = None,
    agent: PlanningAgent = Depends(get_planning_agent),
) -> PlanReviewRecord:
    """Cancel a pending or approved research plan."""
    try:
        return agent.cancel_plan(plan_id, note=body.note if body else None)
    except PlanNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
