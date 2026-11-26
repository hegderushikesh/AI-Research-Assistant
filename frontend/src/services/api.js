/**
 * Centralized API client for communicating with the FastAPI AI Research Assistant backend.
 *
 * All HTTP configuration, timeout management, error normalization, and endpoint wrappers
 * live in this module so presentation components remain strictly decoupled from transport logic.
 */

/**
 * @typedef {'planning'|'awaiting_approval'|'approved'|'running'|'analyzing'|'generating_report'|'completed'|'failed'|'cancelled'} ExecutionStatus
 */

/**
 * @typedef {'pending'|'approved'|'running'|'completed'|'failed'|'cancelled'} TaskStatus
 */

/**
 * @typedef {Object} ResearchTask
 * @property {string} task_id
 * @property {string} description
 * @property {string} tool
 * @property {number} priority
 * @property {string[]} depends_on
 * @property {TaskStatus} status
 */

/**
 * @typedef {Object} ResearchPlan
 * @property {string} research_goal
 * @property {'simple'|'medium'|'complex'} complexity
 * @property {ResearchTask[]} tasks
 */

/**
 * @typedef {Object} ResearchSource
 * @property {'web'|'arxiv'|'semantic_scholar'|'crossref'} source_type
 * @property {string} title
 * @property {string|null} [url]
 * @property {string|null} [pdf_url]
 * @property {string|null} [snippet]
 * @property {string|null} [abstract]
 * @property {string[]} authors
 * @property {string|null} [published_date]
 * @property {number|null} [published_year]
 * @property {string|null} [journal]
 * @property {string|null} [publisher]
 * @property {string|null} [doi]
 * @property {string|null} [external_id]
 * @property {number|null} [citation_count]
 * @property {number|null} [score]
 */

/**
 * @typedef {Object} TaskExecutionRecord
 * @property {string} task_id
 * @property {string} agent_name
 * @property {string} tool
 * @property {TaskStatus} status
 * @property {number} attempts
 * @property {Record<string, any>} arguments
 * @property {any} [output]
 * @property {number} sources_count
 * @property {string|null} [error]
 * @property {string|null} [started_at]
 * @property {string|null} [completed_at]
 * @property {number|null} [duration_ms]
 */

/**
 * @typedef {Object} ProgressUpdate
 * @property {number} event_id
 * @property {string} event
 * @property {string} research_id
 * @property {ExecutionStatus} status
 * @property {string} message
 * @property {string|null} [agent]
 * @property {string|null} [tool]
 * @property {string|null} [task_id]
 * @property {TaskStatus|null} [task_status]
 * @property {number} completed_tasks
 * @property {number} total_tasks
 * @property {number} progress_percent
 * @property {ResearchSource[]} sources_added
 * @property {string[]} findings_summary
 * @property {string|null} [error]
 * @property {string} timestamp
 */

/**
 * @typedef {Object} ResearchProgressResponse
 * @property {string} research_id
 * @property {ExecutionStatus} current_execution_status
 * @property {number} completed_tasks
 * @property {number} total_tasks
 * @property {number} progress_percent
 * @property {number} total_tool_calls
 * @property {number} total_llm_iterations
 * @property {number|null} [duration_ms]
 * @property {Record<string, TaskExecutionRecord>} task_results
 * @property {string[]} errors
 * @property {ProgressUpdate[]} progress_events
 */

/**
 * @typedef {Object} SourceReference
 * @property {number} index
 * @property {string} title
 * @property {string} source_type
 * @property {string[]} authors
 * @property {string|null} [published_date]
 * @property {string|null} [doi]
 * @property {string|null} [url]
 */

/**
 * @typedef {Object} ResearchReport
 * @property {string} title
 * @property {string} executive_summary
 * @property {string} research_methodology
 * @property {Array<{heading: string, content: string}>} detailed_findings
 * @property {string[]} comparisons
 * @property {string[]} limitations
 * @property {string} conclusion
 * @property {SourceReference[]} references
 * @property {string[]} citations
 * @property {string} markdown
 */

/**
 * @typedef {Object} ResearchState
 * @property {string} research_id
 * @property {string} original_question
 * @property {ResearchPlan|null} research_plan
 * @property {Record<string, TaskExecutionRecord>} task_results
 * @property {ResearchSource[]} sources
 * @property {ExecutionStatus} current_execution_status
 * @property {string[]} errors
 * @property {Record<string, any>|null} [analysis]
 * @property {ResearchReport|null} [final_report]
 * @property {number} total_tool_calls
 * @property {number} total_llm_iterations
 * @property {number|null} [duration_ms]
 * @property {ProgressUpdate[]} progress_events
 * @property {string} created_at
 * @property {string} updated_at
 */

/**
 * @typedef {Object} ResearchRunSummary
 * @property {string} research_id
 * @property {string} original_question
 * @property {ExecutionStatus} current_execution_status
 * @property {number} tasks_count
 * @property {number} sources_count
 * @property {number|null} [duration_ms]
 * @property {string} created_at
 * @property {string} updated_at
 */

/**
 * @typedef {Object} HealthStatus
 * @property {string} status
 * @property {string} app_name
 * @property {string} version
 * @property {string} environment
 * @property {string} database
 * @property {{provider: string, base_url: string, model: string}} llm
 */

export const API_CONFIG = Object.freeze({
  baseUrl: (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/+$/, ''),
  timeoutMs: 180_000,
  shortTimeoutMs: 15_000,
})

export const API_BASE_URL = API_CONFIG.baseUrl

/**
 * Structured API error differentiating network/connection failures, timeouts, and HTTP errors.
 */
export class ApiError extends Error {
  /**
   * @param {string} message
   * @param {{ status?: number|null, code?: 'NETWORK_ERROR'|'TIMEOUT'|'HTTP_ERROR', detail?: any }} [meta]
   */
  constructor(message, meta = {}) {
    super(message)
    this.name = 'ApiError'
    this.status = meta.status ?? null
    this.code = meta.code ?? 'HTTP_ERROR'
    this.detail = meta.detail ?? null
  }
}

/**
 * Execute an HTTP JSON request with centralized base URL, timeout, and error handling.
 *
 * @template T
 * @param {string} path - Relative API endpoint path (e.g., '/api/research').
 * @param {RequestInit & { timeoutMs?: number }} [options]
 * @returns {Promise<T>}
 * @throws {ApiError}
 */
async function requestJson(path, options = {}) {
  const { timeoutMs = API_CONFIG.timeoutMs, headers, ...fetchOptions } = options
  const url = `${API_CONFIG.baseUrl}${path.startsWith('/') ? path : `/${path}`}`
  const controller = new AbortController()
  const timerId = window.setTimeout(() => controller.abort(), timeoutMs)

  let response
  try {
    response = await fetch(url, {
      ...fetchOptions,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...headers,
      },
    })
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiError('Request timed out while waiting for the backend server.', {
        code: 'TIMEOUT',
      })
    }
    throw new ApiError(
      `Cannot connect to backend API at ${API_CONFIG.baseUrl}. Ensure FastAPI is running.`,
      { code: 'NETWORK_ERROR', detail: err instanceof Error ? err.message : String(err) },
    )
  } finally {
    window.clearTimeout(timerId)
  }

  let payload = null
  const contentType = response.headers.get('content-type') || ''
  if (contentType.includes('application/json')) {
    try {
      payload = await response.json()
    } catch {
      payload = null
    }
  }

  if (!response.ok) {
    const rawDetail = payload?.detail
    const detailMessage =
      typeof rawDetail === 'string'
        ? rawDetail
        : rawDetail
          ? JSON.stringify(rawDetail)
          : `Request failed with HTTP ${response.status}`
    throw new ApiError(detailMessage, {
      status: response.status,
      code: 'HTTP_ERROR',
      detail: rawDetail ?? payload,
    })
  }

  return /** @type {T} */ (payload)
}

/**
 * Retrieve backend service, database, and local Ollama configuration health.
 *
 * @returns {Promise<HealthStatus>}
 */
export function fetchHealthStatus() {
  return requestJson('/api/v1/health', { timeoutMs: API_CONFIG.shortTimeoutMs })
}

/**
 * Retrieve registered research tools from the backend ToolRegistry.
 *
 * @returns {Promise<Array<{ name: string, description: string, parameters: Record<string, any> }>>}
 */
export function fetchRegisteredTools() {
  return requestJson('/api/research/tools', { timeoutMs: API_CONFIG.shortTimeoutMs })
}

/**
 * POST /api/research — Create a new research session and generate a validated plan.
 *
 * @param {string} question - The user's research question.
 * @param {number} [maxTasks=5] - Maximum number of planned subtasks (1-12).
 * @returns {Promise<ResearchState>}
 */
export function createResearchSession(question, maxTasks = 5) {
  return requestJson('/api/research', {
    method: 'POST',
    body: JSON.stringify({ question, max_tasks: maxTasks }),
  })
}

/**
 * GET /api/research/{research_id} — Retrieve complete research session state.
 *
 * @param {string} researchId
 * @returns {Promise<ResearchState>}
 */
export function getResearchSession(researchId) {
  return requestJson(`/api/research/${encodeURIComponent(researchId)}`, {
    timeoutMs: API_CONFIG.shortTimeoutMs,
  })
}

/**
 * PATCH /api/research/{research_id}/plan — Validate and save user plan edits prior to approval.
 *
 * @param {string} researchId
 * @param {ResearchPlan} plan
 * @returns {Promise<ResearchState>}
 */
export function updateResearchPlan(researchId, plan) {
  return requestJson(`/api/research/${encodeURIComponent(researchId)}/plan`, {
    method: 'PATCH',
    body: JSON.stringify({ plan }),
    timeoutMs: API_CONFIG.shortTimeoutMs,
  })
}

/**
 * POST /api/research/{research_id}/approve — Approve the research plan and begin execution.
 *
 * @param {string} researchId
 * @param {boolean} [background=true] - Execute asynchronously on backend so UI streams progress.
 * @returns {Promise<ResearchState>}
 */
export function approveResearchPlan(researchId, background = true) {
  return requestJson(`/api/research/${encodeURIComponent(researchId)}/approve`, {
    method: 'POST',
    body: JSON.stringify({ background }),
  })
}

/**
 * POST /api/research/{research_id}/cancel — Cancel a pending or running research session.
 *
 * @param {string} researchId
 * @param {string|null} [note=null]
 * @returns {Promise<ResearchState>}
 */
export function cancelResearchSession(researchId, note = null) {
  return requestJson(`/api/research/${encodeURIComponent(researchId)}/cancel`, {
    method: 'POST',
    body: JSON.stringify({ note }),
    timeoutMs: API_CONFIG.shortTimeoutMs,
  })
}

/**
 * GET /api/research/{research_id}/progress — Retrieve current execution progress snapshot.
 *
 * @param {string} researchId
 * @returns {Promise<ResearchProgressResponse>}
 */
export function getResearchProgress(researchId) {
  return requestJson(`/api/research/${encodeURIComponent(researchId)}/progress`, {
    timeoutMs: API_CONFIG.shortTimeoutMs,
  })
}

/**
 * GET /api/research/history — Retrieve previous research sessions.
 *
 * @param {number} [limit=25]
 * @returns {Promise<ResearchRunSummary[]>}
 */
export function getResearchHistory(limit = 25) {
  return requestJson(`/api/research/history?limit=${limit}`, {
    timeoutMs: API_CONFIG.shortTimeoutMs,
  })
}

/**
 * GET /api/research/{research_id}/report — Retrieve the generated final report.
 *
 * @param {string} researchId
 * @returns {Promise<ResearchReport>}
 */
export function getResearchReport(researchId) {
  return requestJson(`/api/research/${encodeURIComponent(researchId)}/report`, {
    timeoutMs: API_CONFIG.shortTimeoutMs,
  })
}

/**
 * GET /api/research/{research_id}/report/pdf — Download the formatted PDF report.
 *
 * @param {string} researchId
 * @param {string} [suggestedTitle]
 * @returns {Promise<string>} Downloaded filename.
 * @throws {ApiError}
 */
export async function downloadResearchReportPdf(researchId, suggestedTitle = '') {
  const url = `${API_CONFIG.baseUrl}/api/research/${encodeURIComponent(researchId)}/report/pdf`
  const controller = new AbortController()
  const timerId = window.setTimeout(() => controller.abort(), API_CONFIG.timeoutMs)

  let response
  try {
    response = await fetch(url, {
      method: 'GET',
      signal: controller.signal,
      headers: { Accept: 'application/pdf' },
    })
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiError('PDF download timed out while waiting for backend.', {
        code: 'TIMEOUT',
      })
    }
    throw new ApiError(
      `Cannot connect to backend API at ${API_CONFIG.baseUrl}. Ensure FastAPI is running.`,
      { code: 'NETWORK_ERROR' },
    )
  } finally {
    window.clearTimeout(timerId)
  }

  if (!response.ok) {
    let detail = `PDF download failed with HTTP ${response.status}`
    try {
      const payload = await response.json()
      if (payload?.detail) detail = String(payload.detail)
    } catch {
      // Ignore non-JSON error body.
    }
    throw new ApiError(detail, { status: response.status, code: 'HTTP_ERROR' })
  }

  const blob = await response.blob()
  const slug = (suggestedTitle || researchId || 'research-report')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/(^-|-$)/g, '')
  const filename = `${slug || 'research-report'}.pdf`

  const blobUrl = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = blobUrl
  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
  URL.revokeObjectURL(blobUrl)

  return filename
}

/**
 * Subscribe to live SSE progress updates for an active research session with
 * automatic exponential-backoff reconnection and terminal-event cleanup.
 *
 * @param {string} researchId
 * @param {{
 *   onOpen?: () => void,
 *   onUpdate: (update: ProgressUpdate) => void,
 *   onReconnect?: (info: { attempt: number, delayMs: number }) => void,
 *   onError?: () => void,
 *   onClose?: () => void,
 *   maxReconnectAttempts?: number,
 * }} handlers
 * @returns {() => void} Close/unsubscribe cleanup callback.
 */
export function subscribeToResearchStream(
  researchId,
  {
    onOpen,
    onUpdate,
    onReconnect,
    onError,
    onClose,
    maxReconnectAttempts = 5,
  },
) {
  let source = null
  let closedByCaller = false
  let reachedTerminal = false
  let reconnectTimer = null
  let reconnectAttempts = 0
  let lastEventId = 0

  const closeAll = () => {
    if (reconnectTimer !== null) {
      window.clearTimeout(reconnectTimer)
      reconnectTimer = null
    }
    if (source) {
      source.close()
      source = null
    }
  }

  const connect = () => {
    if (closedByCaller || reachedTerminal) return
    const query = lastEventId > 0 ? `?last_event_id=${lastEventId}` : ''
    const url = `${API_CONFIG.baseUrl}/api/research/${encodeURIComponent(researchId)}/stream${query}`
    source = new EventSource(url)

    source.onopen = () => {
      reconnectAttempts = 0
      if (onOpen) onOpen()
    }

    source.onmessage = (event) => {
      try {
        /** @type {ProgressUpdate} */
        const parsed = JSON.parse(event.data)
        const numericId = Number(event.lastEventId || parsed.event_id || 0)
        if (numericId > lastEventId) {
          lastEventId = numericId
        }
        onUpdate(parsed)

        const isTerminal =
          ['completed', 'failed', 'cancelled'].includes(parsed.status) ||
          ['research_completed', 'research_failed', 'research_cancelled'].includes(parsed.event)

        if (isTerminal) {
          reachedTerminal = true
          closeAll()
          if (onClose) onClose()
        }
      } catch {
        // Ignore malformed SSE frames.
      }
    }

    source.onerror = () => {
      if (closedByCaller || reachedTerminal) {
        closeAll()
        return
      }
      if (source) {
        source.close()
        source = null
      }
      if (reconnectAttempts >= maxReconnectAttempts) {
        if (onError) onError()
        if (onClose) onClose()
        return
      }
      reconnectAttempts += 1
      const delayMs = Math.min(1000 * 2 ** (reconnectAttempts - 1), 15_000)
      if (onReconnect) onReconnect({ attempt: reconnectAttempts, delayMs })
      reconnectTimer = window.setTimeout(connect, delayMs)
    }
  }

  connect()

  return () => {
    closedByCaller = true
    closeAll()
    if (onClose) onClose()
  }
}
