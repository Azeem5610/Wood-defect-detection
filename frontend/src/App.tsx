import { useCallback, useEffect, useState } from 'react'
import './App.css'
import { getHealth } from './lib/api'
import type { HealthStatus } from './types'
import { Icon } from './components/Icon'
import { InspectionWorkspace } from './components/InspectionWorkspace'
import { HistoryView } from './components/HistoryView'

type View = 'inspect' | 'history'

function App() {
  const [view, setView] = useState<View>('inspect')
  const [health, setHealth] = useState<HealthStatus | null>(null)
  const [healthError, setHealthError] = useState(false)
  const [historyRefresh, setHistoryRefresh] = useState(0)

  const refreshHealth = useCallback(async () => {
    try {
      const response = await getHealth()
      setHealth(response)
      setHealthError(false)
    } catch {
      setHealth(null)
      setHealthError(true)
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    getHealth()
      .then((response) => {
        if (!cancelled) {
          setHealth(response)
          setHealthError(false)
        }
      })
      .catch(() => {
        if (!cancelled) {
          setHealth(null)
          setHealthError(true)
        }
      })
    return () => { cancelled = true }
  }, [])

  const isConnected = health?.database_connected && health.model_file_found

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#top" aria-label="Wood inspection home">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 36 36" fill="none">
              <path d="M5 10.5 18 4l13 6.5v15L18 32 5 25.5v-15Z" stroke="currentColor" strokeWidth="1.6" />
              <path d="M5.6 11 18 17l12.4-6M18 17v14M12 7l12.3 6M24.1 7 12 13" stroke="currentColor" strokeWidth="1.4" />
            </svg>
          </span>
          <span className="brand-copy">
            <strong>Wood inspection</strong>
            <span>Quality workspace</span>
          </span>
        </a>

        <div className="sidebar-section-label">WORKSPACE</div>
        <nav className="primary-nav" aria-label="Main navigation">
          <button
            aria-label="New inspection"
            className={`nav-item ${view === 'inspect' ? 'is-active' : ''}`}
            onClick={() => setView('inspect')}
            type="button"
          >
            <Icon name="scan" />
            <span>New inspection</span>
            <Icon name="chevron" className="nav-chevron" />
          </button>
          <button
            aria-label="Inspection history"
            className={`nav-item ${view === 'history' ? 'is-active' : ''}`}
            onClick={() => setView('history')}
            type="button"
          >
            <Icon name="history" />
            <span>Inspection history</span>
          </button>
        </nav>

        <div className="sidebar-spacer" />
        <div className="sidebar-model">
          <span className="model-indicator" />
          <div>
            <strong>Detection model</strong>
            <span>{health?.model_loaded ? 'Ready for inspection' : 'Loads on first inspection'}</span>
          </div>
        </div>
        <div className="sidebar-footer">
          <span className={`connection-dot ${isConnected ? 'online' : ''}`} />
          <span>{healthError ? 'API unavailable' : isConnected ? 'API and database connected' : 'Checking connection'}</span>
        </div>
      </aside>

      <main className="main-shell" id="top">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <Icon name="chevron-right" />
            <strong>{view === 'inspect' ? 'New inspection' : 'Inspection history'}</strong>
          </div>
          <div className="topbar-right">
            <span className={`service-status ${isConnected ? 'connected' : ''}`}>
              <span className="status-led" />
              {healthError ? 'API offline' : isConnected ? 'System ready' : 'Connecting'}
            </span>
          </div>
        </header>

        {view === 'inspect' ? (
          <InspectionWorkspace
            onInspectionSaved={() => {
              setHistoryRefresh((value) => value + 1)
              void refreshHealth()
            }}
            onOpenHistory={() => setView('history')}
          />
        ) : (
          <HistoryView
            refreshToken={historyRefresh}
            onNewInspection={() => setView('inspect')}
          />
        )}
      </main>
    </div>
  )
}

export default App
