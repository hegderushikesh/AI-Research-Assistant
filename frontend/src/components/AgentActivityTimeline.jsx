import {
  Activity,
  AlertTriangle,
  Bot,
  CheckCircle2,
  Cpu,
  Wrench,
} from 'lucide-react'
import { formatDuration, formatTimestamp } from '../utils/formatters'
import { StatusBadge } from './StatusBadge'

function resolveActiveAgent(state) {
  if (!state) return 'Idle'
  const status = state.current_execution_status
  if (status === 'planning') return 'Planning Agent'
  if (status === 'awaiting_approval') return 'Waiting for User Approval'
  if (status === 'analyzing') return 'Analysis Agent'
  if (status === 'generating_report') return 'Report Generation Agent'
  if (status === 'running') {
    const runningTask = Object.values(state.task_results || {}).find(
      (rec) => rec.status === 'running',
    )
    if (runningTask) return runningTask.agent_name.replace(/_/g, ' ')
    return 'Research Task Agents'
  }
  if (status === 'completed') return 'Orchestrator Complete'
  if (status === 'cancelled') return 'Cancelled'
  if (status === 'failed') return 'Failed'
  return status
}

export function AgentActivityTimeline({ state }) {
  if (!state) return null

  const taskRecords = Object.values(state.task_results || {})
  const events = state.progress_events || []
  const latestEvent = events[events.length - 1]
  const progressPercent =
    latestEvent?.progress_percent ??
    (state.current_execution_status === 'completed' ? 100 : 0)

  return (
    <section className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 overflow-hidden">
      <div className="border-b border-zinc-200 dark:border-zinc-800 px-5 py-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-zinc-500 dark:text-zinc-400" />
            <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
              Agent Activity
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs text-zinc-500 dark:text-zinc-400">
            <span className="inline-flex items-center gap-1.5">
              <Bot className="h-3.5 w-3.5" />
              <span className="capitalize font-medium text-zinc-800 dark:text-zinc-200">
                {resolveActiveAgent(state)}
              </span>
            </span>
            <span className="inline-flex items-center gap-1">
              <Wrench className="h-3.5 w-3.5" />
              {state.total_tool_calls} tool call{state.total_tool_calls === 1 ? '' : 's'}
            </span>
            <span className="inline-flex items-center gap-1">
              <Cpu className="h-3.5 w-3.5" />
              {state.total_llm_iterations} LLM step{state.total_llm_iterations === 1 ? '' : 's'}
            </span>
            {state.duration_ms != null && (
              <span>Duration: {formatDuration(state.duration_ms)}</span>
            )}
          </div>
        </div>

        <div className="space-y-1">
          <div className="flex items-center justify-between text-[11px] text-zinc-500 dark:text-zinc-400">
            <span>{latestEvent?.message || 'Initialized'}</span>
            <span>{Math.round(progressPercent)}%</span>
          </div>
          <div className="h-1.5 w-full rounded-full bg-zinc-100 dark:bg-zinc-800 overflow-hidden">
            <div
              className="h-full rounded-full bg-zinc-900 dark:bg-zinc-100 transition-all duration-300"
              style={{ width: `${Math.min(100, Math.max(0, progressPercent))}%` }}
            />
          </div>
        </div>
      </div>

      {state.errors && state.errors.length > 0 && (
        <div className="border-b border-rose-200 dark:border-rose-900/50 bg-rose-50/70 dark:bg-rose-950/30 px-5 py-3 space-y-1">
          <div className="flex items-center gap-1.5 text-xs font-medium text-rose-700 dark:text-rose-300">
            <AlertTriangle className="h-3.5 w-3.5" />
            Execution Notices / Errors
          </div>
          <ul className="list-disc pl-5 text-xs text-rose-700/90 dark:text-rose-300/90 space-y-0.5">
            {state.errors.map((err, i) => (
              <li key={`${err}-${i}`}>{err}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-zinc-100 dark:divide-zinc-800">
        <div className="p-4 space-y-2.5">
          <h3 className="text-[11px] font-medium uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            Task Execution &amp; Tool Calls
          </h3>
          {taskRecords.length === 0 ? (
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              No tasks scheduled yet.
            </p>
          ) : (
            <div className="space-y-2">
              {taskRecords.map((rec) => (
                <div
                  key={rec.task_id}
                  className="rounded-lg border border-zinc-200 dark:border-zinc-800 bg-zinc-50/60 dark:bg-zinc-950/40 p-3 space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="font-mono text-xs font-medium text-zinc-700 dark:text-zinc-300">
                        {rec.task_id}
                      </span>
                      <span className="text-xs text-zinc-500 dark:text-zinc-400 truncate">
                        {rec.agent_name} · <code className="text-zinc-700 dark:text-zinc-300">{rec.tool}</code>
                      </span>
                    </div>
                    <StatusBadge status={rec.status} />
                  </div>

                  <div className="flex flex-wrap items-center gap-3 text-[11px] text-zinc-500 dark:text-zinc-400">
                    <span>Attempts: {rec.attempts}</span>
                    <span>Sources: {rec.sources_count}</span>
                    {rec.duration_ms != null && <span>{formatDuration(rec.duration_ms)}</span>}
                  </div>

                  {rec.arguments && Object.keys(rec.arguments).length > 0 && (
                    <p className="text-[11px] font-mono text-zinc-500 dark:text-zinc-400 truncate">
                      args: {JSON.stringify(rec.arguments)}
                    </p>
                  )}

                  {rec.error && (
                    <p className="text-xs text-rose-600 dark:text-rose-400">{rec.error}</p>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="p-4 space-y-2.5">
          <h3 className="text-[11px] font-medium uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            Timeline
          </h3>
          {events.length === 0 ? (
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Waiting for orchestrator events...
            </p>
          ) : (
            <ol className="space-y-2 max-h-64 overflow-y-auto pr-1">
              {events.map((evt, idx) => (
                <li key={`${evt.timestamp}-${idx}`} className="flex items-start gap-2.5 text-xs">
                  <CheckCircle2 className="h-3.5 w-3.5 mt-0.5 shrink-0 text-zinc-400 dark:text-zinc-500" />
                  <div className="min-w-0 flex-1">
                    <p className="text-zinc-800 dark:text-zinc-200">{evt.message}</p>
                    <p className="text-[11px] text-zinc-400 dark:text-zinc-500">
                      {formatTimestamp(evt.timestamp)} · {evt.status.replace(/_/g, ' ')}
                    </p>
                  </div>
                </li>
              ))}
            </ol>
          )}
        </div>
      </div>
    </section>
  )
}
