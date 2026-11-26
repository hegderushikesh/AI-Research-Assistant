import { apiRequest } from './apiClient'

/**
 * Fetch backend service, SQLite, and Ollama configuration status.
 * @returns {Promise<{
 *   status: string,
 *   app_name: string,
 *   version: string,
 *   environment: string,
 *   database: string,
 *   llm: { provider: string, base_url: string, model: string }
 * }>}
 */
export function fetchHealthStatus() {
  return apiRequest('/api/v1/health')
}
