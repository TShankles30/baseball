import React, { useState, useEffect, useCallback } from 'react'
import axios from 'axios'
import { Link } from 'react-router-dom'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend,
} from 'recharts'
import LegalBanner from '../components/LegalBanner.jsx'
import PaperTradingBanner from '../components/PaperTradingBanner.jsx'
import GameCard from '../components/GameCard.jsx'
import OpeningLineAlert from '../components/OpeningLineAlert.jsx'
import PortfolioKellyPanel from '../components/PortfolioKellyPanel.jsx'
import StatProgressBar from '../components/StatProgressBar.jsx'
import BetModal from '../components/BetModal.jsx'

const styles = {
  layout: {
    display: 'grid',
    gridTemplateColumns: '320px 1fr 280px',
    gap: '20px',
    alignItems: 'start',
  },
  column: {
    display: 'flex',
    flexDirection: 'column',
    gap: '16px',
  },
  sectionTitle: {
    fontSize: '16px',
    fontWeight: '700',
    color: '#e2e8f0',
    marginBottom: '10px',
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  card: {
    background: '#1e293b',
    border: '1px solid #334155',
    borderRadius: '10px',
    padding: '16px',
  },
  viewAllLink: {
    fontSize: '12px',
    color: '#38bdf8',
    textDecoration: 'none',
    fontWeight: '600',
  },
  emptyText: {
    color: '#475569',
    fontSize: '13px',
    textAlign: 'center',
    padding: '20px 0',
  },
  healthRow: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    padding: '6px 0',
    borderBottom: '1px solid #0f172a',
    fontSize: '13px',
  },
  healthLabel: {
    color: '#94a3b8',
  },
  healthValue: {
    fontWeight: '600',
    color: '#e2e8f0',
  },
}

function BankrollMiniChart({ data }) {
  if (!data || !data.length) return (
    <div style={{ color: '#475569', fontSize: '12px', textAlign: 'center', padding: '16px 0' }}>
      No projection data
    </div>
  )
  return (
    <ResponsiveContainer width="100%" height={100}>
      <LineChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis dataKey="week" hide />
        <YAxis hide />
        <Tooltip
          contentStyle={{ background: '#1e293b', border: '1px solid #334155', fontSize: '11px' }}
          formatter={v => [`$${v.toLocaleString()}`, '']}
        />
        <Line type="monotone" dataKey="p10" stroke="#ef4444" dot={false} strokeWidth={1} strokeDasharray="4 2" />
        <Line type="monotone" dataKey="p50" stroke="#38bdf8" dot={false} strokeWidth={2} />
        <Line type="monotone" dataKey="p90" stroke="#22c55e" dot={false} strokeWidth={1} strokeDasharray="4 2" />
      </LineChart>
    </ResponsiveContainer>
  )
}

export default function Dashboard() {
  const [games, setGames] = useState([])
  const [gamesLoading, setGamesLoading] = useState(true)
  const [alerts, setAlerts] = useState([])
  const [projection, setProjection] = useState([])
  const [health, setHealth] = useState(null)
  const [paperMode, setPaperMode] = useState(false)
  const [modalOpen, setModalOpen] = useState(false)
  const [modalPrefill, setModalPrefill] = useState({})

  const openBet = useCallback((prefill) => {
    setModalPrefill(prefill)
    setModalOpen(true)
  }, [])

  useEffect(() => {
    axios.get('/api/paper/status').then(r => setPaperMode(r.data?.paper_trading_mode === true)).catch(() => {})

    axios.get('/api/games/today')
      .then(r => { setGames(r.data?.games || r.data || []); setGamesLoading(false) })
      .catch(() => setGamesLoading(false))

    axios.get('/api/bankroll/projection')
      .then(r => setProjection((r.data?.weekly_data || r.data || []).slice(0, 52)))
      .catch(() => {})

    axios.get('/api/bankroll/health').then(r => setHealth(r.data)).catch(() => {})
  }, [])

  useEffect(() => {
    const fetchAlerts = () => {
      axios.get('/api/alerts/opening-lines')
        .then(r => setAlerts(r.data?.alerts || r.data || []))
        .catch(() => {})
    }
    fetchAlerts()
    const interval = setInterval(fetchAlerts, 30000)
    return () => clearInterval(interval)
  }, [])

  return (
    <div>
      <div style={styles.layout}>
        {/* Left column */}
        <div style={styles.column}>
          <div style={styles.card}>
            <div style={styles.sectionTitle}>
              <span>Opening Line Alerts</span>
              <Link to="/opening-lines" style={styles.viewAllLink}>All →</Link>
            </div>
            {alerts.length === 0 ? (
              <div style={styles.emptyText}>No new alerts</div>
            ) : (
              alerts.slice(0, 3).map((alert, idx) => (
                <OpeningLineAlert key={alert.id || idx} alert={alert} onBet={openBet} />
              ))
            )}
          </div>
          <PortfolioKellyPanel />
        </div>

        {/* Center column */}
        <div style={styles.column}>
          <div style={styles.sectionTitle}>
            <span>Today's Games</span>
            <Link to="/games" style={styles.viewAllLink}>See all →</Link>
          </div>
          {gamesLoading ? (
            <div style={{ color: '#94a3b8', fontSize: '14px' }}>Loading...</div>
          ) : games.length === 0 ? (
            <div style={{ color: '#475569', fontSize: '14px', textAlign: 'center', paddingTop: '40px' }}>
              No games found for today
            </div>
          ) : (
            games.map((game, idx) => (
              <GameCard key={game.game_id || game.id || idx} game={game} onBet={openBet} />
            ))
          )}
        </div>

        {/* Right column */}
        <div style={styles.column}>
          <StatProgressBar />

          <div style={styles.card}>
            <div style={styles.sectionTitle}>
              <span>Bankroll Projection</span>
              <Link to="/bankroll" style={styles.viewAllLink}>Full →</Link>
            </div>
            <BankrollMiniChart data={projection} />
            <div style={{ display: 'flex', gap: '12px', marginTop: '8px', justifyContent: 'center' }}>
              {[{ color: '#ef4444', label: 'P10' }, { color: '#38bdf8', label: 'P50' }, { color: '#22c55e', label: 'P90' }].map(l => (
                <div key={l.label} style={{ display: 'flex', alignItems: 'center', gap: '4px', fontSize: '10px', color: '#64748b' }}>
                  <div style={{ width: '14px', height: '2px', background: l.color }} />
                  {l.label}
                </div>
              ))}
            </div>
          </div>

          {health && (
            <div style={styles.card}>
              <div style={{ ...styles.sectionTitle, marginBottom: '8px' }}>
                <span>Account Health</span>
              </div>
              {[
                { label: 'Bankroll', value: health.bankroll != null ? `$${health.bankroll.toLocaleString()}` : '—' },
                { label: 'Unit Size', value: health.unit_size != null ? `$${health.unit_size}` : '—' },
                { label: 'Win Rate (30d)', value: health.win_rate_30d != null ? `${(health.win_rate_30d * 100).toFixed(1)}%` : '—' },
                { label: 'ROI (30d)', value: health.roi_30d != null ? `${(health.roi_30d * 100).toFixed(1)}%` : '—' },
                { label: 'Avg CLV', value: health.avg_clv != null ? `${health.avg_clv >= 0 ? '+' : ''}${health.avg_clv.toFixed(1)} bps` : '—' },
              ].map(row => (
                <div key={row.label} style={styles.healthRow}>
                  <span style={styles.healthLabel}>{row.label}</span>
                  <span style={styles.healthValue}>{row.value}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <BetModal
        isOpen={modalOpen}
        onClose={() => setModalOpen(false)}
        prefill={modalPrefill}
      />
    </div>
  )
}
