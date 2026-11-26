import { useCallback, useEffect, useRef, useState } from 'react'
import {
  ApiError,
  approveResearchPlan,
  cancelResearchSession,
  createResearchSession,
  fetchRegisteredTools,
  getResearchHistory,
  getResearchProgress,
  getResearchReport,
  getResearchSession,
  subscribeToResearchStream,
  updateResearchPlan,
} from '../services/api'

const ACTIVE_STATUSES = new Set([
  'planning',
  'approved',
  'running',
  'analyzing',
  'generating_report',
])

const TERMINAL_STATUSES = new Set(['completed', 'failed', 'cancelled'])

function formatErrorMessage(err, fallback) {
  if (err instanceof ApiError) return err.message
  if (err instanceof Error) return err.message
  return fallback
}

function mergeUniqueSources(existingSources = [], addedSources = []) {
  if (!addedSources.length) return existingSources
  const seen = new Set(
    existingSources.map((s) => `${s.source_type}|${s.url || s.doi || s.title.toLowerCase()}`),
  )
  const merged = [...existingSources]
  for (const src of addedSources) {
    const key = `${src.source_type}|${src.url || src.doi || src.title.toLowerCase()}`
    if (!seen.has(key)) {
      seen.add(key)
      merged.push(src)
    }
  }
  return merged
}

/**
 * State & orchestration hook connecting the Research Workspace UI to the FastAPI backend
 * with real-time SSE EventSource streaming, reconnection, and clean teardown.
 */
export function useResearchWorkspace() {
  const [history, setHistory] = useState([])
  const [historyLoading, setHistoryLoading] = useState(true)
  const [tools, setTools] = useState([])
  const [activeRun, setActiveRun] = useState(null)
  const [loadingRun, setLoadingRun] = useState(false)
  const [loadingReport, setLoadingReport] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [actionPending, setActionPending] = useState(false)
  const [backendDisconnected, setBackendDisconnected] = useState(false)
  const [streamStatus, setStreamStatus] = useState('idle')
  const [activeAgent, setActiveAgent] = useState(null)
  const [activeTool, setActiveTool] = useState(null)
  const [error, setError] = useState(null)
  const streamCleanupRef = useRef(null)

  const closeActiveStream = useCallback(() => {
    if (streamCleanupRef.current) {
      streamCleanupRef.current()
      streamCleanupRef.current = null
    }
    setStreamStatus('closed')
  }, [])

  const handleApiError = useCallback((err, fallbackMessage) => {
    if (err instanceof ApiError && err.code === 'NETWORK_ERROR') {
      setBackendDisconnected(true)
    }
    const msg = formatErrorMessage(err, fallbackMessage)
    setError(msg)
    return msg
  }, [])

  const refreshHistory = useCallback(async () => {
    setHistoryLoading(true)
    try {
      const runs = await getResearchHistory()
      setHistory(Array.isArray(runs) ? runs : [])
      setBackendDisconnected(false)
    } catch (err) {
      if (err instanceof ApiError && err.code === 'NETWORK_ERROR') {
        setBackendDisconnected(true)
      }
    } finally {
      setHistoryLoading(false)
    }
  }, [])

  useEffect(() => {
    let active = true

    getResearchHistory()
      .then((runs) => {
        if (!active) return
        setHistory(Array.isArray(runs) ? runs : [])
        setBackendDisconnected(false)
      })
      .catch((err) => {
        if (active && err instanceof ApiError && err.code === 'NETWORK_ERROR') {
          setBackendDisconnected(true)
        }
      })
      .finally(() => {
        if (active) setHistoryLoading(false)
      })

    fetchRegisteredTools()
      .then((list) => {
        if (active && Array.isArray(list)) setTools(list)
      })
      .catch(() => {
        // Handled via connection banner if backend is unreachable.
      })

    return () => {
      active = false
    }
  }, [])

  const activeRunId = activeRun?.research_id ?? null
  const activeRunStatus = activeRun?.current_execution_status ?? null

  // Connect EventSource while a research run is active; close immediately on completion/cancel.
  useEffect(() => {
    if (!activeRunId || !activeRunStatus || !ACTIVE_STATUSES.has(activeRunStatus)) {
      if (streamCleanupRef.current) {
        streamCleanupRef.current()
        streamCleanupRef.current = null
      }
      return undefined
    }

    let effectDisposed = false
    let syncInFlight = false

    const finalizeRunState = async () => {
      if (syncInFlight || effectDisposed) return
      syncInFlight = true
      try {
        const fullState = await getResearchSession(activeRunId)
        if (effectDisposed) return

        if (
          !fullState.final_report &&
          ['completed', 'failed'].includes(fullState.current_execution_status)
        ) {
          setLoadingReport(true)
          try {
            const report = await getResearchReport(activeRunId)
            if (!effectDisposed) fullState.final_report = report
          } catch {
            // Report absent on early failure/cancel.
          } finally {
            if (!effectDisposed) setLoadingReport(false)
          }
        }

        if (!effectDisposed) {
          setActiveRun(fullState)
          setActiveAgent(null)
          setActiveTool(null)
          refreshHistory()
        }
      } catch {
        // Keep last known SSE state if final fetch fails briefly.
      } finally {
        syncInFlight = false
      }
    }

    const applyProgressSnapshot = async () => {
      try {
        const progress = await getResearchProgress(activeRunId)
        if (effectDisposed) return
        setBackendDisconnected(false)

        if (TERMINAL_STATUSES.has(progress.current_execution_status)) {
          await finalizeRunState()
        }
      } catch (err) {
        if (!effectDisposed && err instanceof ApiError && err.code === 'NETWORK_ERROR') {
          setBackendDisconnected(true)
        }
      }
    }

    const unsubscribe = subscribeToResearchStream(activeRunId, {
      onOpen: () => {
        if (!effectDisposed) {
          setStreamStatus('connected')
          setBackendDisconnected(false)
        }
      },
      onReconnect: () => {
        if (!effectDisposed) setStreamStatus('reconnecting')
      },
      onUpdate: (evt) => {
        if (effectDisposed) return
        setStreamStatus('connected')
        setBackendDisconnected(false)

        if (evt.agent) setActiveAgent(evt.agent)
        if (evt.event === 'tool_called' && evt.tool) {
          setActiveTool(evt.tool)
        } else if (evt.event === 'task_completed' || evt.event === 'error') {
          setActiveTool(null)
        }

        setActiveRun((prev) => {
          if (!prev || prev.research_id !== activeRunId) return prev

          const existingEvents = prev.progress_events || []
          const alreadyLogged =
            evt.event_id > 0 && existingEvents.some((item) => item.event_id === evt.event_id)
          const nextEvents = alreadyLogged ? existingEvents : [...existingEvents, evt]

          const nextTaskResults = { ...(prev.task_results || {}) }
          if (evt.task_id && nextTaskResults[evt.task_id]) {
            const existingRec = nextTaskResults[evt.task_id]
            nextTaskResults[evt.task_id] = {
              ...existingRec,
              status: evt.task_status || existingRec.status,
              sources_count:
                evt.sources_added && evt.sources_added.length > 0
                  ? evt.sources_added.length
                  : existingRec.sources_count,
              error: evt.error ?? existingRec.error,
              attempts:
                evt.event === 'tool_called' ? existingRec.attempts + 1 : existingRec.attempts,
            }
          }

          const nextPlan = prev.research_plan
            ? {
                ...prev.research_plan,
                tasks: prev.research_plan.tasks.map((task) =>
                  task.task_id === evt.task_id && evt.task_status
                    ? { ...task, status: evt.task_status }
                    : task,
                ),
              }
            : prev.research_plan

          const nextErrors =
            evt.error && !prev.errors.includes(evt.error)
              ? [...prev.errors, evt.error]
              : prev.errors

          return {
            ...prev,
            current_execution_status: evt.status,
            research_plan: nextPlan,
            task_results: nextTaskResults,
            sources: mergeUniqueSources(prev.sources, evt.sources_added || []),
            errors: nextErrors,
            progress_events: nextEvents,
            total_tool_calls:
              evt.event === 'tool_called' ? prev.total_tool_calls + 1 : prev.total_tool_calls,
          }
        })

        if (
          TERMINAL_STATUSES.has(evt.status) ||
          ['research_completed', 'research_failed', 'research_cancelled'].includes(evt.event)
        ) {
          finalizeRunState()
        }
      },
      onError: () => {
        if (!effectDisposed) {
          setStreamStatus('closed')
          applyProgressSnapshot()
        }
      },
      onClose: () => {
        if (!effectDisposed) setStreamStatus('closed')
      },
    })

    streamCleanupRef.current = unsubscribe
    const fallbackPoll = window.setInterval(applyProgressSnapshot, 5000)

    return () => {
      effectDisposed = true
      unsubscribe()
      if (streamCleanupRef.current === unsubscribe) {
        streamCleanupRef.current = null
      }
      window.clearInterval(fallbackPoll)
    }
  }, [activeRunId, activeRunStatus, refreshHistory])

  const submitQuestion = useCallback(
    async (question, maxTasks = 5) => {
      closeActiveStream()
      setSubmitting(true)
      setError(null)
      setActiveAgent('planning_agent')
      setActiveTool(null)
      try {
        const created = await createResearchSession(question, maxTasks)
        setBackendDisconnected(false)
        setActiveRun(created)
        setActiveAgent(null)
        await refreshHistory()
        return created
      } catch (err) {
        setActiveAgent(null)
        handleApiError(err, 'Failed to create research session.')
        throw err
      } finally {
        setSubmitting(false)
      }
    },
    [closeActiveStream, handleApiError, refreshHistory],
  )

  const selectRun = useCallback(
    async (researchId) => {
      closeActiveStream()
      setLoadingRun(true)
      setError(null)
      setActiveAgent(null)
      setActiveTool(null)
      try {
        const state = await getResearchSession(researchId)
        setBackendDisconnected(false)
        if (!state.final_report && state.current_execution_status === 'completed') {
          setLoadingReport(true)
          try {
            state.final_report = await getResearchReport(researchId)
          } catch {
            // Keep session state even if report endpoint returns 409.
          } finally {
            setLoadingReport(false)
          }
        }
        setActiveRun(state)
        setStreamStatus(ACTIVE_STATUSES.has(state.current_execution_status) ? 'connecting' : 'idle')
      } catch (err) {
        handleApiError(err, 'Failed to load research session.')
      } finally {
        setLoadingRun(false)
      }
    },
    [closeActiveStream, handleApiError],
  )

  const startNewResearch = useCallback(() => {
    closeActiveStream()
    setActiveRun(null)
    setActiveAgent(null)
    setActiveTool(null)
    setStreamStatus('idle')
    setError(null)
  }, [closeActiveStream])

  const savePlanEdits = useCallback(
    async (updatedPlan) => {
      if (!activeRun) return null
      setActionPending(true)
      setError(null)
      try {
        const updated = await updateResearchPlan(activeRun.research_id, updatedPlan)
        setBackendDisconnected(false)
        setActiveRun(updated)
        await refreshHistory()
        return updated
      } catch (err) {
        handleApiError(err, 'Failed to update research plan.')
        throw err
      } finally {
        setActionPending(false)
      }
    },
    [activeRun, handleApiError, refreshHistory],
  )

  const approveRun = useCallback(async () => {
    if (!activeRun) return null
    setActionPending(true)
    setError(null)
    setStreamStatus('connecting')
    try {
      const started = await approveResearchPlan(activeRun.research_id, true)
      setBackendDisconnected(false)
      setActiveRun(started)
      await refreshHistory()
      return started
    } catch (err) {
      setStreamStatus('idle')
      handleApiError(err, 'Failed to approve research plan.')
      throw err
    } finally {
      setActionPending(false)
    }
  }, [activeRun, handleApiError, refreshHistory])

  const cancelRun = useCallback(
    async (note = 'Cancelled from workspace') => {
      if (!activeRun) return null
      setActionPending(true)
      setError(null)
      closeActiveStream()
      setActiveAgent(null)
      setActiveTool(null)
      try {
        const cancelled = await cancelResearchSession(activeRun.research_id, note)
        setBackendDisconnected(false)
        setActiveRun(cancelled)
        await refreshHistory()
        return cancelled
      } catch (err) {
        handleApiError(err, 'Failed to cancel research execution.')
        throw err
      } finally {
        setActionPending(false)
      }
    },
    [activeRun, closeActiveStream, handleApiError, refreshHistory],
  )

  return {
    history,
    historyLoading,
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
