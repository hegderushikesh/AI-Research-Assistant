import {
  Check,
  Edit3,
  GitBranch,
  Play,
  Plus,
  Save,
  Trash2,
  X,
  XCircle,
} from 'lucide-react'
import { useState } from 'react'
import { StatusBadge } from './StatusBadge'

export function ResearchPlanPanel({
  plan,
  executionStatus,
  tools,
  actionPending,
  onSavePlan,
  onApprove,
  onCancel,
}) {
  const [editing, setEditing] = useState(false)
  const [draftPlan, setDraftPlan] = useState(null)

  if (!plan) {
    return (
      <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 p-6 text-sm text-zinc-500 dark:text-zinc-400">
        Generating research plan...
      </div>
    )
  }

  const isAwaitingApproval = executionStatus === 'awaiting_approval'
  const isCancellable = [
    'awaiting_approval',
    'approved',
    'running',
    'analyzing',
    'generating_report',
  ].includes(executionStatus)

  const availableToolNames =
    tools.length > 0
      ? tools.map((t) => t.name)
      : [...new Set(plan.tasks.map((t) => t.tool))]

  const startEditing = () => {
    setDraftPlan(JSON.parse(JSON.stringify(plan)))
    setEditing(true)
  }

  const cancelEditing = () => {
    setEditing(false)
    setDraftPlan(null)
  }

  const handleSave = async () => {
    if (!draftPlan) return
    try {
      await onSavePlan(draftPlan)
      setEditing(false)
      setDraftPlan(null)
    } catch {
      // Validation error surfaced by parent.
    }
  }

  const updateTask = (index, patch) => {
    setDraftPlan((prev) => {
      const nextTasks = prev.tasks.map((t, i) => (i === index ? { ...t, ...patch } : t))
      return { ...prev, tasks: nextTasks }
    })
  }

  const toggleDependency = (taskIndex, depId) => {
    setDraftPlan((prev) => {
      const target = prev.tasks[taskIndex]
      const exists = target.depends_on.includes(depId)
      const nextDeps = exists
        ? target.depends_on.filter((id) => id !== depId)
        : [...target.depends_on, depId]
      return {
        ...prev,
        tasks: prev.tasks.map((t, i) => (i === taskIndex ? { ...t, depends_on: nextDeps } : t)),
      }
    })
  }

  const addTask = () => {
    setDraftPlan((prev) => {
      const nextNum = prev.tasks.length + 1
      const existingIds = new Set(prev.tasks.map((t) => t.task_id))
      let candidateId = `task_${nextNum}`
      let counter = nextNum
      while (existingIds.has(candidateId)) {
        counter += 1
        candidateId = `task_${counter}`
      }
      return {
        ...prev,
        tasks: [
          ...prev.tasks,
          {
            task_id: candidateId,
            description: 'Describe subtask objective...',
            tool: availableToolNames[0] || 'arxiv_search',
            priority: prev.tasks.length + 1,
            depends_on: [],
            status: 'pending',
          },
        ],
      }
    })
  }

  const removeTask = (taskId) => {
    setDraftPlan((prev) => ({
      ...prev,
      tasks: prev.tasks
        .filter((t) => t.task_id !== taskId)
        .map((t) => ({
          ...t,
          depends_on: t.depends_on.filter((dep) => dep !== taskId),
        })),
    }))
  }

  const displayedPlan = editing && draftPlan ? draftPlan : plan

  return (
    <section className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-200 dark:border-zinc-800 px-5 py-4">
        <div className="space-y-1 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
              Research Plan
            </h2>
            <span className="rounded-md border border-zinc-200 dark:border-zinc-700 bg-zinc-50 dark:bg-zinc-800 px-2 py-0.5 text-[11px] font-medium capitalize text-zinc-600 dark:text-zinc-300">
              {displayedPlan.complexity}
            </span>
            <StatusBadge status={executionStatus} />
          </div>
          {editing ? (
            <input
              type="text"
              value={draftPlan.research_goal}
              onChange={(e) =>
                setDraftPlan((prev) => ({ ...prev, research_goal: e.target.value }))
              }
              className="mt-1 w-full rounded-md border border-zinc-300 dark:border-zinc-700 bg-zinc-50 dark:bg-zinc-800 px-2.5 py-1 text-xs text-zinc-900 dark:text-zinc-100 focus:outline-none"
            />
          ) : (
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              {displayedPlan.research_goal}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {isAwaitingApproval && !editing && (
            <>
              <button
                type="button"
                onClick={startEditing}
                disabled={actionPending}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-700 dark:text-zinc-200 hover:bg-zinc-50 dark:hover:bg-zinc-700 transition-colors cursor-pointer"
              >
                <Edit3 className="h-3.5 w-3.5" />
                Edit Plan
              </button>
              <button
                type="button"
                onClick={onApprove}
                disabled={actionPending}
                className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-900 dark:bg-zinc-100 px-3.5 py-1.5 text-xs font-medium text-white dark:text-zinc-900 hover:bg-zinc-800 dark:hover:bg-zinc-200 disabled:opacity-50 transition-colors cursor-pointer"
              >
                <Play className="h-3.5 w-3.5" />
                Approve &amp; Run
              </button>
            </>
          )}

          {editing && (
            <>
              <button
                type="button"
                onClick={cancelEditing}
                disabled={actionPending}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 dark:border-zinc-700 px-3 py-1.5 text-xs font-medium text-zinc-600 dark:text-zinc-300 hover:bg-zinc-50 dark:hover:bg-zinc-800 cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
                Cancel Edit
              </button>
              <button
                type="button"
                onClick={handleSave}
                disabled={actionPending}
                className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-900 dark:bg-zinc-100 px-3.5 py-1.5 text-xs font-medium text-white dark:text-zinc-900 hover:bg-zinc-800 dark:hover:bg-zinc-200 cursor-pointer"
              >
                <Save className="h-3.5 w-3.5" />
                Save Plan
              </button>
            </>
          )}

          {isCancellable && !editing && (
            <button
              type="button"
              onClick={() => onCancel('Cancelled by user')}
              disabled={actionPending}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 dark:border-rose-900/60 bg-rose-50 dark:bg-rose-950/40 px-3 py-1.5 text-xs font-medium text-rose-700 dark:text-rose-300 hover:bg-rose-100 dark:hover:bg-rose-950/70 transition-colors cursor-pointer"
            >
              <XCircle className="h-3.5 w-3.5" />
              Cancel
            </button>
          )}
        </div>
      </div>

      <div className="divide-y divide-zinc-100 dark:divide-zinc-800">
        {displayedPlan.tasks.map((task, idx) => (
          <div key={task.task_id} className="px-5 py-3.5 space-y-2.5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="flex items-start gap-3 min-w-0 flex-1">
                <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-zinc-200 dark:border-zinc-700 bg-zinc-50 dark:bg-zinc-800 text-[11px] font-semibold text-zinc-600 dark:text-zinc-300">
                  {task.priority}
                </span>

                <div className="min-w-0 flex-1 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-[11px] font-medium text-zinc-500 dark:text-zinc-400">
                      {task.task_id}
                    </span>

                    {editing ? (
                      <select
                        value={task.tool}
                        onChange={(e) => updateTask(idx, { tool: e.target.value })}
                        className="rounded-md border border-zinc-300 dark:border-zinc-700 bg-zinc-50 dark:bg-zinc-800 px-2 py-0.5 text-xs font-medium text-zinc-800 dark:text-zinc-200"
                      >
                        {availableToolNames.map((toolName) => (
                          <option key={toolName} value={toolName}>
                            {toolName}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <span className="rounded-md bg-zinc-100 dark:bg-zinc-800 px-2 py-0.5 font-mono text-[11px] text-zinc-700 dark:text-zinc-300">
                        {task.tool}
                      </span>
                    )}

                    {task.depends_on.length > 0 && !editing && (
                      <span className="inline-flex items-center gap-1 text-[11px] text-zinc-500 dark:text-zinc-400">
                        <GitBranch className="h-3 w-3" />
                        depends on {task.depends_on.join(', ')}
                      </span>
                    )}
                  </div>

                  {editing ? (
                    <div className="space-y-2">
                      <textarea
                        rows={2}
                        value={task.description}
                        onChange={(e) => updateTask(idx, { description: e.target.value })}
                        className="w-full rounded-md border border-zinc-300 dark:border-zinc-700 bg-zinc-50 dark:bg-zinc-800 px-2.5 py-1.5 text-xs text-zinc-900 dark:text-zinc-100 focus:outline-none"
                      />
                      <div className="flex flex-wrap items-center gap-3 text-[11px] text-zinc-500 dark:text-zinc-400">
                        <label className="inline-flex items-center gap-1">
                          <span>Priority:</span>
                          <input
                            type="number"
                            min={1}
                            max={12}
                            value={task.priority}
                            onChange={(e) =>
                              updateTask(idx, { priority: Math.max(1, Number(e.target.value) || 1) })
                            }
                            className="w-14 rounded border border-zinc-300 dark:border-zinc-700 bg-zinc-50 dark:bg-zinc-800 px-1.5 py-0.5 text-zinc-800 dark:text-zinc-200"
                          />
                        </label>

                        {draftPlan.tasks.length > 1 && (
                          <div className="flex flex-wrap items-center gap-2">
                            <span>Depends on:</span>
                            {draftPlan.tasks
                              .filter((other) => other.task_id !== task.task_id)
                              .map((other) => {
                                const checked = task.depends_on.includes(other.task_id)
                                return (
                                  <button
                                    key={other.task_id}
                                    type="button"
                                    onClick={() => toggleDependency(idx, other.task_id)}
                                    className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono cursor-pointer ${
                                      checked
                                        ? 'border-zinc-900 bg-zinc-900 text-white dark:border-zinc-100 dark:bg-zinc-100 dark:text-zinc-900'
                                        : 'border-zinc-300 dark:border-zinc-700 text-zinc-600 dark:text-zinc-300'
                                    }`}
                                  >
                                    {checked && <Check className="h-2.5 w-2.5" />}
                                    {other.task_id}
                                  </button>
                                )
                              })}
                          </div>
                        )}
                      </div>
                    </div>
                  ) : (
                    <p className="text-sm text-zinc-800 dark:text-zinc-200">{task.description}</p>
                  )}
                </div>
              </div>

              <div className="flex items-center gap-2">
                <StatusBadge status={task.status} />
                {editing && draftPlan.tasks.length > 1 && (
                  <button
                    type="button"
                    onClick={() => removeTask(task.task_id)}
                    className="rounded-md p-1 text-zinc-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/40 dark:hover:text-rose-400 cursor-pointer"
                    aria-label={`Remove ${task.task_id}`}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            </div>
          </div>
        ))}
      </div>

      {editing && (
        <div className="border-t border-zinc-100 dark:border-zinc-800 px-5 py-3 bg-zinc-50/70 dark:bg-zinc-900">
          <button
            type="button"
            onClick={addTask}
            className="inline-flex items-center gap-1.5 rounded-md border border-dashed border-zinc-300 dark:border-zinc-700 px-3 py-1.5 text-xs font-medium text-zinc-600 dark:text-zinc-300 hover:border-zinc-400 dark:hover:border-zinc-500 cursor-pointer"
          >
            <Plus className="h-3.5 w-3.5" />
            Add Subtask
          </button>
        </div>
      )}
    </section>
  )
}
