import { useCallback, useEffect, useState } from 'react'
import {
  approveResearchRun,
  cancelResearchRun,
  fetchRegisteredTools,
  getResearchRun,
  listResearchRuns,
  startResearchRun,
  subscribeToResearchStream,
  updateResearchPlan,
} from '../services/researchService'

const ACTIVE_STATUSES = new Set([
  'planning',
  'approved',
  'running',
  'analyzing',
  'generating_report',
])

export function useResearchWorkspace() {
  const [history, setHistory] = useState([])
  const [historyLoading, setHistoryLoading] = useState(true)
  const [tools, setTools] = useState([])
  const [activeRun, setActiveRun] = useState(null)
  const [loadingRun, setLoadingRun] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [actionPending, setActionPending] = useState(false)
  const [error, setError] = useState(null)

  const refreshHistory = useCallback(async () => {
    try {
      const runs = await listResearchRuns()
      setHistory(Array.isArray(runs) ? runs : [])
    } catch {
      // History fetch errors are non-fatal when backend is booting.
    } finally {
      setHistoryLoading(false)
    }
  }, [])

  useEffect(() => {
    let active = true

    listResearchRuns()
      .then((runs) => {
        if (active) setHistory(Array.isArray(runs) ? runs : [])
      })
      .catch(() => {
        // History fetch errors are non-fatal when backend is booting.
      })
      .finally(() => {
        if (active) setHistoryLoading(false)
      })

    fetchRegisteredTools()
      .then((list) => {
        if (active && Array.isArray(list)) setTools(list)
      })
      .catch(() => {
        // Ignore if backend is currently offline; status banner handles connectivity.
      })

    return () => {
      active = false
    }
  }, [])

  const activeRunId = activeRun?.research_id ?? null
  const activeRunStatus = activeRun?.current_execution_status ?? null

  // Stream live SSE progress and sync full ResearchState while run is active.
  useEffect(() => {
    if (!activeRunId || !activeRunStatus || !ACTIVE_STATUSES.has(activeRunStatus)) {
      return undefined
    }

    let cancelled = false

    const syncFullState = async () => {
      try {
        const fresh = await getResearchRun(activeRunId)
        if (!cancelled) {
          setActiveRun(fresh)
          if (!ACTIVE_STATUSES.has(fresh.current_execution_status)) {
            refreshHistory()
          }
        }
      } catch {
        // Keep polling gracefully.
      }
    }

    const unsubscribe = subscribeToResearchStream(activeRunId, {
      onUpdate: () => {
        syncFullState()
      },
      onError: () => {
        syncFullState()
      },
    })

    const pollInterval = window.setInterval(syncFullState, 2500)

    return () => {
      cancelled = true
      unsubscribe()
      window.clearInterval(pollInterval)
    }
  }, [activeRunId, activeRunStatus, refreshHistory])

  const submitQuestion = useCallback(
    async (question, maxTasks = 5) => {
      setSubmitting(true)
      setError(null)
      try {
        const created = await startResearchRun(question, maxTasks)
        setActiveRun(created)
        await refreshHistory()
        return created
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Failed to create research plan.'
        setError(msg)
        throw err
      } finally {
        setSubmitting(false)
      }
    },
    [refreshHistory],
  )

  const selectRun = useCallback(async (researchId) => {
    setLoadingRun(true)
    setError(null)
    try {
      const state = await getResearchRun(researchId)
      setActiveRun(state)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load research run.')
    } finally {
      setLoadingRun(false)
    }
  }, [])

  const startNewResearch = useCallback(() => {
    setActiveRun(null)
    setError(null)
  }, [])

  const savePlanEdits = useCallback(
    async (updatedPlan) => {
      if (!activeRun) return null
      setActionPending(true)
      setError(null)
      try {
        const updated = await updateResearchPlan(activeRun.research_id, updatedPlan)
        setActiveRun(updated)
        await refreshHistory()
        return updated
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Failed to update research plan.'
        setError(msg)
        throw err
      } finally {
        setActionPending(false)
      }
    },
    [activeRun, refreshHistory],
  )

  const approveRun = useCallback(async () => {
    if (!activeRun) return null
    setActionPending(true)
    setError(null)
    try {
      const started = await approveResearchRun(activeRun.research_id, true)
      setActiveRun(started)
      await refreshHistory()
      return started
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to start execution.'
      setError(msg)
      throw err
    } finally {
      setActionPending(false)
    }
  }, [activeRun, refreshHistory])

  const cancelRun = useCallback(
    async (note = 'Cancelled from workspace') => {
      if (!activeRun) return null
      setActionPending(true)
      setError(null)
      try {
        const cancelled = await cancelResearchRun(activeRun.research_id, note)
        setActiveRun(cancelled)
        await refreshHistory()
        return cancelled
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Failed to cancel research run.'
        setError(msg)
        throw err
      } finally {
        setActionPending(false)
      }
    },
    [activeRun, refreshHistory],
  )

  return {
    history,
    historyLoading,
    tools,
    activeRun,
    loadingRun,
    submitting,
    actionPending,
    error,
    clearError: () => setError(null),
    submitQuestion,
    selectRun,
    startNewResearch,
    savePlanEdits,
    approveRun,
    cancelRun,
    refreshHistory,
  }
}
