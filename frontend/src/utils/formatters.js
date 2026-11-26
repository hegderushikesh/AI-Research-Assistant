/**
 * Format an ISO or Date timestamp into a concise local time string.
 * @param {Date|string|null|undefined} value
 * @returns {string}
 */
export function formatTimestamp(value) {
  if (!value) return '—'
  const date = value instanceof Date ? value : new Date(value)
  if (Number.isNaN(date.getTime())) return '—'
  return date.toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}

/**
 * Format duration in milliseconds into a clean human-readable string.
 * @param {number|null|undefined} durationMs
 * @returns {string}
 */
export function formatDuration(durationMs) {
  if (typeof durationMs !== 'number' || Number.isNaN(durationMs)) return '—'
  if (durationMs < 1000) return `${Math.round(durationMs)} ms`
  const seconds = durationMs / 1000
  if (seconds < 60) return `${seconds.toFixed(1)} s`
  const mins = Math.floor(seconds / 60)
  const rem = Math.round(seconds % 60)
  return `${mins}m ${rem}s`
}

/**
 * Extract the clean hostname/domain from a URL.
 * @param {string|null|undefined} url
 * @returns {string}
 */
export function extractDomain(url) {
  if (!url) return 'Unknown domain'
  try {
    return new URL(url).hostname.replace(/^www\./, '')
  } catch {
    return 'External link'
  }
}

/**
 * Format an ISO date string into a short readable date.
 * @param {string|null|undefined} value
 * @returns {string|null}
 */
export function formatPublishedDate(value) {
  if (!value) return null
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return value
  return parsed.toLocaleDateString([], {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  })
}
