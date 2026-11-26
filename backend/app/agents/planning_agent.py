"""Planning Agent that decomposes research questions into validated execution plans."""

from collections import deque
from datetime import datetime, timezone
import logging
import re
import uuid

from app.schemas.plan import PlanReviewRecord, ResearchPlan
from app.services.llm_service import OllamaLLMService
from app.tools.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")


class PlanValidationError(ValueError):
    """Raised when a generated ResearchPlan violates structural or safety rules."""


class PlanNotFoundError(KeyError):
    """Raised when a requested plan_id does not exist in the review store."""


class PlanStateError(ValueError):
    """Raised on an invalid plan review state transition (e.g. approving cancelled plan)."""


def _tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _are_descriptions_redundant(desc_a: str, desc_b: str, threshold: float = 0.85) -> bool:
    """Detect identical or near-duplicate task descriptions on the same tool."""
    norm_a = " ".join(_WORD_RE.findall(desc_a.lower()))
    norm_b = " ".join(_WORD_RE.findall(desc_b.lower()))
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    tokens_a = _tokenize(desc_a)
    tokens_b = _tokenize(desc_b)
    union = tokens_a | tokens_b
    if not union:
        return False
    return (len(tokens_a & tokens_b) / len(union)) >= threshold


class PlanningAgent:
    """Decomposes a research question into a validated, tool-grounded ResearchPlan."""

    def __init__(
        self,
        llm_service: OllamaLLMService,
        registry: ToolRegistry,
        *,
        max_tasks: int = 6,
        store: dict[str, PlanReviewRecord] | None = None,
    ) -> None:
        if max_tasks < 1:
            raise ValueError("max_tasks must be at least 1.")
        self.llm_service = llm_service
        self.registry = registry
        self.max_tasks = max_tasks
        self._store: dict[str, PlanReviewRecord] = store if store is not None else {}

    def _build_system_prompt(self, max_tasks: int) -> str:
        """Build a planning prompt listing only currently registered tools."""
        tool_defs = self.registry.get_tool_definitions()
        if not tool_defs:
            raise PlanValidationError("No tools are registered in ToolRegistry for planning.")

        tool_lines = []
        for tool_def in tool_defs:
            params = list((tool_def.parameters.get("properties") or {}).keys())
            tool_lines.append(
                f"- {tool_def.name}: {tool_def.description} (inputs: {', '.join(params)})"
            )
        tools_block = "\n".join(tool_lines)

        return (
            "You are an AI Research Planning Agent. Your job is ONLY to analyze the user's "
            "research question and produce a structured JSON ResearchPlan. Do NOT execute "
            "code, do NOT generate executable scripts, and do NOT invent tools.\n\n"
            f"Available registered tools:\n{tools_block}\n\n"
            "Rules:\n"
            "1. Set 'research_goal' to a concise statement of the user's objective.\n"
            "2. Set 'complexity' to 'simple', 'medium', or 'complex'.\n"
            f"3. Create between 1 and {max_tasks} distinct, non-duplicate tasks.\n"
            "4. Use sequential task_id values ('task_1', 'task_2', ...).\n"
            "5. Assign each task's 'tool' strictly to one of the exact registered tool names above. "
            "Every task must be a concrete research step using a registered tool; never create "
            "synthesis-only tasks or use 'none'.\n"
            "6. Assign integer 'priority' starting at 1 (highest priority).\n"
            "7. Use 'depends_on' only when a task genuinely requires an earlier task's output; "
            "dependencies must be acyclic.\n"
            "8. Set every task's 'status' to 'pending'.\n"
            "9. For simple questions, create 1-2 focused tasks; for complex questions, decompose "
            "into complementary subtasks without redundant/duplicate queries on the same tool.\n"
            "10. Choose ONLY the 2-3 most relevant tools based on domain — never invoke all tools unnecessarily:\n"
            "   - Biomedical, clinical, disease, or cancer research -> use pubmed_search, openalex_search, crossref_search (do NOT use arxiv_search)\n"
            "   - Computer science, AI, physics, or math preprints -> use arxiv_search, openalex_search\n"
            "   - General web / current industry trends -> use web_search\n"
            "   - Exact DOI, journal, and publisher metadata -> use crossref_search\n"
            "Examples:\n"
            "- 'Latest cancer treatment research' -> tools: pubmed_search, openalex_search, crossref_search\n"
            "- 'Latest developments in Agentic AI' -> tools: web_search, arxiv_search, openalex_search"
        )

    def _build_constrained_schema(self, max_tasks: int) -> dict:
        """Restrict the JSON schema sent to the LLM to registered tools and max_tasks."""
        schema = ResearchPlan.model_json_schema()
        allowed_tools = self.registry.list_tools()
        task_props = (
            schema.get("$defs", {})
            .get("ResearchTask", {})
            .get("properties", {})
        )
        if "tool" in task_props and allowed_tools:
            task_props["tool"]["enum"] = allowed_tools
        if "tasks" in schema.get("properties", {}):
            schema["properties"]["tasks"]["maxItems"] = max_tasks
        return schema

    def validate_plan(
        self,
        plan: ResearchPlan,
        *,
        max_tasks: int | None = None,
    ) -> ResearchPlan:
        """Validate tool existence, task limits, duplicates, and DAG acyclicity."""
        limit = max_tasks if max_tasks is not None else self.max_tasks
        if limit < 1:
            raise ValueError("max_tasks must be at least 1.")

        if not plan.research_goal.strip():
            raise PlanValidationError("Plan 'research_goal' must not be empty.")

        if not plan.tasks:
            raise PlanValidationError("Plan must contain at least one task.")

        if len(plan.tasks) > limit:
            raise PlanValidationError(
                f"Plan contains {len(plan.tasks)} tasks, exceeding max_tasks={limit}."
            )

        seen_ids: set[str] = set()
        for task in plan.tasks:
            if task.task_id in seen_ids:
                raise PlanValidationError(f"Duplicate task_id '{task.task_id}' in plan.")
            seen_ids.add(task.task_id)

            if not self.registry.has_tool(task.tool):
                raise PlanValidationError(
                    f"Unknown or unregistered tool '{task.tool}' in task '{task.task_id}'. "
                    f"Allowed tools: {self.registry.list_tools()}"
                )

        # Check duplicate/redundant tasks per tool.
        tasks_by_tool: dict[str, list[str]] = {}
        for task in plan.tasks:
            existing_descriptions = tasks_by_tool.setdefault(task.tool, [])
            for prev_desc in existing_descriptions:
                if _are_descriptions_redundant(prev_desc, task.description):
                    raise PlanValidationError(
                        f"Duplicate or redundant task detected for tool '{task.tool}' "
                        f"in '{task.task_id}'."
                    )
            existing_descriptions.append(task.description)

        # Validate dependency references and ensure the dependency graph is a DAG.
        indegree: dict[str, int] = {task.task_id: 0 for task in plan.tasks}
        dependents: dict[str, list[str]] = {task.task_id: [] for task in plan.tasks}

        for task in plan.tasks:
            for dep_id in task.depends_on:
                if dep_id == task.task_id:
                    raise PlanValidationError(
                        f"Task '{task.task_id}' cannot depend on itself."
                    )
                if dep_id not in seen_ids:
                    raise PlanValidationError(
                        f"Task '{task.task_id}' depends on unknown task '{dep_id}'."
                    )
                dependents[dep_id].append(task.task_id)
                indegree[task.task_id] += 1

        queue = deque(tid for tid, deg in indegree.items() if deg == 0)
        visited = 0
        while queue:
            current = queue.popleft()
            visited += 1
            for nxt in dependents[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)

        if visited != len(plan.tasks):
            raise PlanValidationError("Circular dependency detected in research plan.")

        # Enforce clean initial 'pending' state on all newly planned tasks.
        normalized_tasks = [task.model_copy(update={"status": "pending"}) for task in plan.tasks]
        return plan.model_copy(update={"tasks": normalized_tasks})

    async def create_plan(
        self,
        question: str,
        *,
        max_tasks: int | None = None,
        max_repair_attempts: int = 1,
    ) -> ResearchPlan:
        """Generate and validate a ResearchPlan for the user's question using local Qwen."""
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Research question must not be empty.")

        limit = max_tasks if max_tasks is not None else self.max_tasks
        system_prompt = self._build_system_prompt(limit)
        constrained_schema = self._build_constrained_schema(limit)
        messages: list[dict[str, str]] = [{"role": "user", "content": clean_question}]

        last_error: Exception | None = None
        for attempt in range(max_repair_attempts + 1):
            result = await self.llm_service.generate_structured_response(
                messages=messages,
                response_schema=constrained_schema,
                system_prompt=system_prompt,
                temperature=0.1,
                think=False,
            )
            candidate = ResearchPlan.model_validate(result["structured_output"])
            try:
                validated = self.validate_plan(candidate, max_tasks=limit)
                logger.info(
                    "Generated valid ResearchPlan: complexity=%s tasks=%d",
                    validated.complexity,
                    len(validated.tasks),
                )
                return validated
            except PlanValidationError as exc:
                last_error = exc
                logger.warning(
                    "Generated plan failed validation (attempt %d/%d): %s",
                    attempt + 1,
                    max_repair_attempts + 1,
                    exc,
                )
                if attempt < max_repair_attempts:
                    messages.append({"role": "assistant", "content": result["content"]})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your previous plan failed validation: {exc}. "
                                "Fix ONLY those validation issues and return a valid ResearchPlan JSON."
                            ),
                        }
                    )

        assert last_error is not None
        raise last_error

    async def create_for_review(
        self,
        question: str,
        *,
        max_tasks: int | None = None,
    ) -> PlanReviewRecord:
        """Create a validated plan and store it awaiting user approval."""
        plan = await self.create_plan(question, max_tasks=max_tasks)
        plan_id = f"plan_{uuid.uuid4().hex[:12]}"
        record = PlanReviewRecord(
            plan_id=plan_id,
            question=question.strip(),
            approval_status="pending_review",
            plan=plan,
        )
        self._store[plan_id] = record
        return record

    def get_plan_record(self, plan_id: str) -> PlanReviewRecord:
        """Fetch a stored PlanReviewRecord or raise PlanNotFoundError."""
        if plan_id not in self._store:
            raise PlanNotFoundError(f"Research plan '{plan_id}' was not found.")
        return self._store[plan_id]

    def approve_plan(self, plan_id: str, *, note: str | None = None) -> PlanReviewRecord:
        """Mark a pending plan as approved by the user before any future execution."""
        record = self.get_plan_record(plan_id)
        if record.approval_status == "cancelled":
            raise PlanStateError(f"Cannot approve cancelled plan '{plan_id}'.")

        approved_tasks = [
            task.model_copy(update={"status": "approved"}) for task in record.plan.tasks
        ]
        updated = record.model_copy(
            update={
                "approval_status": "approved",
                "plan": record.plan.model_copy(update={"tasks": approved_tasks}),
                "note": note if note is not None else record.note,
                "updated_at": datetime.now(timezone.utc),
            }
        )
        self._store[plan_id] = updated
        logger.info("Approved research plan: plan_id=%s", plan_id)
        return updated

    def cancel_plan(self, plan_id: str, *, note: str | None = None) -> PlanReviewRecord:
        """Cancel a pending or approved plan before execution."""
        record = self.get_plan_record(plan_id)
        cancelled_tasks = [
            task.model_copy(update={"status": "cancelled"}) for task in record.plan.tasks
        ]
        updated = record.model_copy(
            update={
                "approval_status": "cancelled",
                "plan": record.plan.model_copy(update={"tasks": cancelled_tasks}),
                "note": note if note is not None else record.note,
                "updated_at": datetime.now(timezone.utc),
            }
        )
        self._store[plan_id] = updated
        logger.info("Cancelled research plan: plan_id=%s", plan_id)
        return updated
