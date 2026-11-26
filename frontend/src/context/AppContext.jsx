import { useEffect, useState } from 'react'
import { AppContext } from './context'

function getInitialTheme() {
  if (typeof window === 'undefined') return 'light'
  const stored = window.localStorage.getItem('research_theme')
  if (stored === 'dark' || stored === 'light') return stored
  return 'light'
}

export function AppProvider({ children }) {
  const [theme, setTheme] = useState(getInitialTheme)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const appName = import.meta.env.VITE_APP_NAME || 'AI Research Assistant'

  useEffect(() => {
    const root = document.documentElement
    if (theme === 'dark') {
      root.classList.add('dark')
    } else {
      root.classList.remove('dark')
    }
    window.localStorage.setItem('research_theme', theme)
  }, [theme])

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'light' ? 'dark' : 'light'))
  }

  return (
    <AppContext.Provider
      value={{
        appName,
        theme,
        toggleTheme,
        sidebarOpen,
        setSidebarOpen,
      }}
    >
      {children}
    </AppContext.Provider>
  )
}
