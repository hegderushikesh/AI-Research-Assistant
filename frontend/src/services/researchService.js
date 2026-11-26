import { API_BASE_URL, apiRequest } from './apiClient'

export function fetchRegisteredTools() {
  return apiRequest('/api/research/tools')
}

export function listResearchRuns(limit = 25) {
  return apiRequest(`/api/research/runs?limit=${limit}`)
}

export function startResearchRun(question, maxTasks = 5) {
  return apiRequest('/api/research/runs', {
    method: 'POST',
    body: JSON.stringify({ question, max_tasks: maxTasks }),
  })
}

export function getResearchRun(researchId) {
  return apiRequest(`/api/research/runs/${researchId}`)
}

export function updateResearchPlan(researchId, plan) {
  return apiRequest(`/api/research/runs/${researchId}/plan`, {
    method: 'PATCH',
    body: JSON.stringify({ plan }),
  })
}

export function approveResearchRun(researchId, background = true) {
  return apiRequest(`/api/research/runs/${researchId}/approve`, {
    method: 'POST',
    body: JSON.stringify({ background }),
  })
}

export function cancelResearchRun(researchId, note = null) {
  return apiRequest(`/api/research/runs/${researchId}/cancel`, {
    method: 'POST',
    body: JSON.stringify({ note }),
  })
}

/**
 * Subscribe to live SSE progress updates for a research run.
 * @param {string} researchId
 * @param {{ onUpdate: (data: any) => void, onError?: () => void }} handlers
 * @returns {() => void} cleanup function
 */
export function subscribeToResearchStream(researchId, { onUpdate, onError }) {
  const source = new EventSource(`${API_BASE_URL}/api/research/runs/${researchId}/stream`)

  source.onmessage = (event) => {
    try {
      const parsed = JSON.parse(event.data)
      onUpdate(parsed)
      if (['completed', 'failed', 'cancelled'].includes(parsed.status)) {
        source.close()
      }
    } catch {
      // Ignore malformed SSE frames.
    }
  }

  source.onerror = () => {
    source.close()
    if (onError) onError()
  }

  return () => {
    source.close()
  }
}
