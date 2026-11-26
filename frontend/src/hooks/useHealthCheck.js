import { useCallback, useEffect, useState } from 'react'
import { fetchHealthStatus } from '../services/healthService'

/**
 * Hook that retrieves and refreshes backend health status.
 */
export function useHealthCheck() {
  const [health, setHealth] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [lastChecked, setLastChecked] = useState(null)

  const refresh = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await fetchHealthStatus()
      setHealth(data)
      setLastChecked(new Date())
    } catch (err) {
      setHealth(null)
      setError(err instanceof Error ? err.message : 'Unable to reach backend API')
      setLastChecked(new Date())
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let active = true

    fetchHealthStatus()
      .then((data) => {
        if (!active) return
        setHealth(data)
        setError(null)
        setLastChecked(new Date())
      })
      .catch((err) => {
        if (!active) return
        setHealth(null)
        setError(err instanceof Error ? err.message : 'Unable to reach backend API')
        setLastChecked(new Date())
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [])

  return { health, loading, error, lastChecked, refresh }
}
