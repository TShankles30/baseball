import React, { useState, useEffect } from 'react'
import { Routes, Route, Link, useLocation } from 'react-router-dom'
import axios from 'axios'

import Dashboard from './pages/Dashboard.jsx'
import GameList from './pages/GameList.jsx'
import GameDetail from './pages/GameDetail.jsx'
import KProps from './pages/KProps.jsx'
import BetTracker from './pages/BetTracker.jsx'
import BankrollProjector from './pages/BankrollProjector.jsx'
import OpeningLineMonitor from './pages/OpeningLineMonitor.jsx'
import PaperTrading from './pages/PaperTrading.jsx'
import ModelInsights from './pages/ModelInsights.jsx'
import VarianceDashboard from './pages/VarianceDashboard.jsx'
import LegalBanner from './components/LegalBanner.jsx'

const styles = {
  app: {
    minHeight: '100vh',
    background: '#0f172a',
    color: '#e2e8f0',
  },
  nav: {
    background: '#1e293b',
    borderBottom: '1px solid #334155',
    position: 'sticky',
    top: 0,
    zIndex: 100,
  },
  navInner: {
    maxWidth: '1400px',
    margin: '0 auto',
    padding: '0 16px',
    display: 'flex',
    alignItems: 'center',
    gap: '4px',
    height: '56px',
    overflowX: 'auto',
  },
  logo: {
    fontWeight: '700',
    fontSize: '18px',
    color: '#38bdf8',
    marginRight: '16px',
    whiteSpace: 'nowrap',
    textDecoration: 'none',
  },
  navLink: {
    padding: '6px 12px',
    borderRadius: '6px',
    color: '#94a3b8',
    textDecoration: 'none',
    fontSize: '14px',
    whiteSpace: 'nowrap',
    transition: 'all 0.15s',
  },
  navLinkActive: {
    padding: '6px 12px',
    borderRadius: '6px',
    color: '#e2e8f0',
    textDecoration: 'none',
    fontSize: '14px',
    whiteSpace: 'nowrap',
    background: '#334155',
    fontWeight: '600',
  },
  paperBanner: {
    background: '#d97706',
    color: '#fff',
    textAlign: 'center',
    padding: '8px 16px',
    fontSize: '14px',
    fontWeight: '600',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    gap: '8px',
  },
  paperBannerLink: {
    color: '#fff',
    textDecoration: 'underline',
    cursor: 'pointer',
  },
  main: {
    maxWidth: '1400px',
    margin: '0 auto',
    padding: '24px 16px',
  },
}

const NAV_LINKS = [
  { to: '/', label: 'Dashboard' },
  { to: '/games', label: 'Games' },
  { to: '/kprops', label: 'K Props' },
  { to: '/tracker', label: 'Bet Tracker' },
  { to: '/bankroll', label: 'Bankroll' },
  { to: '/opening-lines', label: 'Opening Lines' },
  { to: '/paper-trading', label: 'Paper Trading' },
  { to: '/model', label: 'Model Insights' },
  { to: '/variance', label: 'Variance' },
]

export default function App() {
  const location = useLocation()
  const [paperMode, setPaperMode] = useState(false)

  useEffect(() => {
    axios.get('/api/paper/status')
      .then(res => {
        setPaperMode(res.data?.paper_trading_mode === true)
      })
      .catch(() => {})
  }, [])

  return (
    <div style={styles.app}>
      <LegalBanner />
      <nav style={styles.nav}>
        {paperMode && (
          <div style={styles.paperBanner}>
            <span>PAPER TRADING MODE — No real money at risk.</span>
            <Link to="/paper-trading" style={styles.paperBannerLink}>
              Review readiness →
            </Link>
          </div>
        )}
        <div style={styles.navInner}>
          <Link to="/" style={styles.logo}>⚾ MLB Model</Link>
          {NAV_LINKS.map(link => (
            <Link
              key={link.to}
              to={link.to}
              style={location.pathname === link.to ? styles.navLinkActive : styles.navLink}
            >
              {link.label}
            </Link>
          ))}
        </div>
      </nav>
      <main style={styles.main}>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/games" element={<GameList />} />
          <Route path="/game/:gameId" element={<GameDetail />} />
          <Route path="/kprops" element={<KProps />} />
          <Route path="/tracker" element={<BetTracker />} />
          <Route path="/bankroll" element={<BankrollProjector />} />
          <Route path="/opening-lines" element={<OpeningLineMonitor />} />
          <Route path="/paper-trading" element={<PaperTrading />} />
          <Route path="/model" element={<ModelInsights />} />
          <Route path="/variance" element={<VarianceDashboard />} />
        </Routes>
      </main>
    </div>
  )
}
