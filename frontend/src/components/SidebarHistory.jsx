import { Clock, Compass, History, Plus, Sparkles, X } from 'lucide-react'
import { formatDuration } from '../utils/formatters'

const DOT_COLOR = {
  completed: 'bg-emerald-500',
  failed: 'bg-rose-500',
  cancelled: 'bg-zinc-400',
  awaiting_approval: 'bg-amber-500',
  running: 'bg-blue-500',
  analyzing: 'bg-violet-500',
  generating_report: 'bg-violet-500',
}

export function SidebarHistory({
  appName,
  history,
  historyLoading,
  activeRunId,
  onSelectRun,
  onNewResearch,
  health,
  healthError,
  mobileOpen,
  onCloseMobile,
}) {
  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-zinc-950/40 md:hidden"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 w-72 flex flex-col border-r border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 transition-transform duration-200 md:static md:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between px-4 h-14 border-b border-zinc-200 dark:border-zinc-800">
          <button
            type="button"
            onClick={() => {
              onNewResearch()
              onCloseMobile()
            }}
            className="flex items-center gap-2.5 text-left cursor-pointer"
          >
            <span className="flex h-7 w-7 items-center justify-center rounded-md bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900">
              <Compass className="h-4 w-4" />
            </span>
            <span className="text-sm font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
              {appName}
            </span>
          </button>

          <button
            type="button"
            onClick={onCloseMobile}
            className="rounded-md p-1 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800 md:hidden"
            aria-label="Close sidebar"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-3">
          <button
            type="button"
            onClick={() => {
              onNewResearch()
              onCloseMobile()
            }}
            className="w-full flex items-center justify-center gap-2 rounded-lg border border-zinc-200 dark:border-zinc-700 bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900 px-3 py-2 text-sm font-medium hover:bg-zinc-800 dark:hover:bg-zinc-200 transition-colors cursor-pointer"
          >
            <Plus className="h-4 w-4" />
            New Research
          </button>
        </div>

        <div className="px-4 py-2 flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
          <History className="h-3.5 w-3.5" />
          <span>Recent Research</span>
        </div>

        <nav className="flex-1 overflow-y-auto px-2 pb-4 space-y-1" aria-label="Research history">
          {historyLoading ? (
            <div className="space-y-2 px-2 py-2">
              <div className="h-12 rounded-lg bg-zinc-100 dark:bg-zinc-800 animate-pulse" />
              <div className="h-12 rounded-lg bg-zinc-100 dark:bg-zinc-800 animate-pulse" />
            </div>
          ) : history.length === 0 ? (
            <div className="px-3 py-6 text-center text-xs text-zinc-500 dark:text-zinc-400">
              No research sessions yet. Ask a question to begin.
            </div>
          ) : (
            history.map((item) => {
              const isSelected = item.research_id === activeRunId
              const dotCls = DOT_COLOR[item.current_execution_status] || 'bg-zinc-400'
              return (
                <button
                  key={item.research_id}
                  type="button"
                  onClick={() => {
                    onSelectRun(item.research_id)
                    onCloseMobile()
                  }}
                  className={`w-full text-left rounded-lg px-3 py-2.5 transition-colors cursor-pointer border ${
                    isSelected
                      ? 'border-zinc-300 bg-zinc-100 dark:border-zinc-700 dark:bg-zinc-800'
                      : 'border-transparent hover:bg-zinc-50 dark:hover:bg-zinc-800/60'
                  }`}
                >
                  <div className="flex items-start gap-2">
                    <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${dotCls}`} />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-xs font-medium text-zinc-900 dark:text-zinc-100">
                        {item.original_question}
                      </p>
                      <div className="mt-1 flex items-center gap-2 text-[11px] text-zinc-500 dark:text-zinc-400">
                        <span>{item.sources_count} sources</span>
                        <span>·</span>
                        <span className="inline-flex items-center gap-1">
                          <Clock className="h-3 w-3" />
                          {formatDuration(item.duration_ms)}
                        </span>
                      </div>
                    </div>
                  </div>
                </button>
              )
            })
          )}
        </nav>

        <div className="border-t border-zinc-200 dark:border-zinc-800 px-4 py-3 text-xs">
          <div className="flex items-center justify-between text-zinc-600 dark:text-zinc-400">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <Sparkles className="h-3.5 w-3.5" />
              {health?.llm?.model || 'Local Qwen'}
            </span>
            <span
              className={`inline-flex items-center gap-1 text-[11px] font-medium ${
                healthError
                  ? 'text-rose-600 dark:text-rose-400'
                  : health
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : 'text-zinc-400'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  healthError ? 'bg-rose-500' : health ? 'bg-emerald-500' : 'bg-zinc-400'
                }`}
              />
              {healthError ? 'Offline' : health ? 'Connected' : 'Checking'}
            </span>
          </div>
        </div>
      </aside>
    </>
  )
}
