import { Menu, Moon, Plus, Sun } from 'lucide-react'
import { SidebarHistory } from '../components/SidebarHistory'
import { useAppContext } from '../hooks/useAppContext'

export function DashboardLayout({
  children,
  history,
  historyLoading,
  activeRun,
  onSelectRun,
  onNewResearch,
  health,
  healthError,
}) {
  const { appName, theme, toggleTheme, sidebarOpen, setSidebarOpen } = useAppContext()

  return (
    <div className="min-h-screen flex bg-zinc-50 dark:bg-zinc-950 text-zinc-900 dark:text-zinc-100">
      <SidebarHistory
        appName={appName}
        history={history}
        historyLoading={historyLoading}
        activeRunId={activeRun?.research_id ?? null}
        onSelectRun={onSelectRun}
        onNewResearch={onNewResearch}
        health={health}
        healthError={healthError}
        mobileOpen={sidebarOpen}
        onCloseMobile={() => setSidebarOpen(false)}
      />

      <div className="flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-20 h-14 border-b border-zinc-200 dark:border-zinc-800 bg-white/85 dark:bg-zinc-900/85 backdrop-blur px-4 md:px-6 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="rounded-md p-1.5 text-zinc-600 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800 md:hidden cursor-pointer"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>

            <div className="min-w-0">
              <p className="truncate text-sm font-medium text-zinc-800 dark:text-zinc-200">
                {activeRun ? activeRun.original_question : 'Research Dashboard'}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {activeRun && (
              <button
                type="button"
                onClick={onNewResearch}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-800 px-2.5 py-1.5 text-xs font-medium text-zinc-700 dark:text-zinc-200 hover:bg-zinc-50 dark:hover:bg-zinc-700 transition-colors cursor-pointer"
              >
                <Plus className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">New Research</span>
              </button>
            )}

            <button
              type="button"
              onClick={toggleTheme}
              className="rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-800 p-1.5 text-zinc-600 dark:text-zinc-300 hover:bg-zinc-50 dark:hover:bg-zinc-700 transition-colors cursor-pointer"
              aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`}
              title={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`}
            >
              {theme === 'light' ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main className="flex-1 px-4 md:px-8 py-6 max-w-6xl w-full mx-auto">{children}</main>
      </div>
    </div>
  )
}
