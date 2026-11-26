import { AppProvider } from './context/AppContext'
import { useHealthCheck } from './hooks/useHealthCheck'
import { useResearchWorkspace } from './hooks/useResearchWorkspace'
import { DashboardLayout } from './layouts/DashboardLayout'
import { DashboardPage } from './pages/DashboardPage'

function WorkspaceShell() {
  const { health, error: healthError } = useHealthCheck()
  const workspace = useResearchWorkspace()

  return (
    <DashboardLayout
      history={workspace.history}
      historyLoading={workspace.historyLoading}
      activeRun={workspace.activeRun}
      onSelectRun={workspace.selectRun}
      onNewResearch={workspace.startNewResearch}
      health={health}
      healthError={healthError}
    >
      <DashboardPage workspace={workspace} healthError={healthError} />
    </DashboardLayout>
  )
}

export function App() {
  return (
    <AppProvider>
      <WorkspaceShell />
    </AppProvider>
  )
}

export default App
