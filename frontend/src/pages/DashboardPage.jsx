import { useState } from 'react'
import { AgentActivityTimeline } from '../components/AgentActivityTimeline'
import { FinalReportViewer } from '../components/FinalReportViewer'
import { ResearchInputHero } from '../components/ResearchInputHero'
import { ResearchPlanPanel } from '../components/ResearchPlanPanel'
import { SourceExplorer } from '../components/SourceExplorer'
import { StatusBadge } from '../components/StatusBadge'

const ACTIVE_RUN_STATUSES = new Set([
  'planning',
  'approved',
  'running',
  'analyzing',
  'generating_report',
])

export function DashboardPage({
  workspace,
  healthError,
}) {
  const [activeTab, setActiveTab] = useState('all')

  const {
    history,
    tools,
    activeRun,
    loadingRun,
    loadingReport,
    submitting,
    actionPending,
    backendDisconnected,
    streamStatus,
    activeAgent,
    activeTool,
    error,
    clearError,
    submitQuestion,
    selectRun,
    savePlanEdits,
    approveRun,
    cancelRun,
    refreshHistory,
  } = workspace

  if (loadingRun && !activeRun) {
    return (
      <div className="space-y-4 py-8">
        <div className="h-24 rounded-xl bg-zinc-200/70 dark:bg-zinc-800 animate-pulse" />
        <div className="h-64 rounded-xl bg-zinc-200/70 dark:bg-zinc-800 animate-pulse" />
      </div>
    )
  }

  if (!activeRun) {
    return (
      <div className="space-y-4">
        {(healthError || backendDisconnected) && (
          <div
            role="alert"
            className="mx-auto max-w-3xl flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-200 dark:border-amber-900/60 bg-amber-50 dark:bg-amber-950/30 px-4 py-3 text-xs text-amber-800 dark:text-amber-300"
          >
            <span>
              Backend API unreachable ({healthError || 'connection failed'}). Start FastAPI on port
              8000 and retry.
            </span>
            <button
              type="button"
              onClick={refreshHistory}
              className="font-medium underline cursor-pointer"
            >
              Retry Connection
            </button>
          </div>
        )}

        <ResearchInputHero
          onSubmit={submitQuestion}
          submitting={submitting}
          history={history}
          onSelectRun={selectRun}
          error={error}
        />
      </div>
    )
  }

  const isRunning = ACTIVE_RUN_STATUSES.has(activeRun.current_execution_status)
  const sourcesCount = activeRun.sources?.length || 0

  const tabs = [
    { id: 'all', label: 'Workspace' },
    { id: 'plan', label: 'Plan & Activity' },
    { id: 'sources', label: `Sources (${sourcesCount})` },
    { id: 'report', label: 'Final Report' },
  ]

  return (
    <div className="space-y-6">
      {error && (
        <div
          role="alert"
          className="flex items-center justify-between gap-3 rounded-xl border border-rose-200 dark:border-rose-900/60 bg-rose-50 dark:bg-rose-950/40 px-4 py-3 text-xs md:text-sm text-rose-700 dark:text-rose-300"
        >
          <span>{error}</span>
          <button
            type="button"
            onClick={clearError}
            className="text-xs font-medium underline cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      <section className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-5 py-4 space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1 min-w-0">
            <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-500 dark:text-zinc-400">
              <span className="font-mono">{activeRun.research_id}</span>
              <StatusBadge status={activeRun.current_execution_status} />
            </div>
            <h1 className="text-lg md:text-xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-50">
              {activeRun.original_question}
            </h1>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 pt-1 border-t border-zinc-100 dark:border-zinc-800">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${activeTab === tab.id
                  ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900'
                  : 'text-zinc-600 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-800'
                }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </section>

      {(activeTab === 'all' || activeTab === 'plan') && (
        <div className="space-y-6">
          <ResearchPlanPanel
            plan={activeRun.research_plan}
            executionStatus={activeRun.current_execution_status}
            tools={tools}
            actionPending={actionPending}
            onSavePlan={savePlanEdits}
            onApprove={approveRun}
            onCancel={cancelRun}
          />
          <AgentActivityTimeline
            state={activeRun}
            streamStatus={streamStatus}
            activeAgent={activeAgent}
            activeTool={activeTool}
          />
        </div>
      )}

      {(activeTab === 'all' || activeTab === 'report') && (
        <FinalReportViewer
          report={activeRun.final_report}
          researchId={activeRun.research_id}
          loading={isRunning || loadingReport}
        />
      )}

      {(activeTab === 'all' || activeTab === 'sources') && (
        <SourceExplorer sources={activeRun.sources} loading={isRunning} />
      )}
    </div>
  )
}
