import React, { useState, useEffect } from 'react'
import axios from 'axios'

const EXPOSURE_CAP = 10

const styles = {
  container: {
    background: '#1e293b',
    border: '1px solid #334155',
    borderRadius: '8px',
    padding: '16px',
  },
  title: {
    fontSize: '14px',
    fontWeight: '700',
    color: '#e2e8f0',
    marginBottom: '4px',
  },
  explanation: {
    fontSize: '11px',
    color: '#64748b',
    marginBottom: '14px',
    lineHeight: '1.5',
  },
  table: {
    width: '100%',
    borderCollapse: 'collapse',
    fontSize: '12px',
  },
  th: {
    textAlign: 'left',
    padding: '6px 8px',
    color: '#64748b',
    borderBottom: '1px solid #334155',
    fontWeight: '600',
    fontSize: '11px',
    textTransform: 'uppercase',
    letterSpacing: '0.04em',
  },
  td: {
    padding: '7px 8px',
    borderBottom: '1px solid #1e293b',
    color: '#cbd5e1',
  },
  tdBold: {
    padding: '7px 8px',
    borderBottom: '1px solid #1e293b',
    color: '#e2e8f0',
    fontWeight: '600',
  },
  exposureRow: {
    marginTop: '14px',
    padding: '10px 12px',
    borderRadius: '6px',
    fontSize: '13px',
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  warningText: {
    fontSize: '11px',
    marginTop: '6px',
    color: '#fbbf24',
  },
  badge: {
    display: 'inline-block',
    padding: '2px 6px',
    borderRadius: '4px',
    fontSize: '10px',
    fontWeight: '700',
  },
}

function unitsBadge(units) {
  const color = units >= 2 ? '#22c55e' : units >= 1 ? '#38bdf8' : '#64748b'
  return (
    <span style={{ ...styles.badge, background: `${color}22`, color, border: `1px solid ${color}55` }}>
      {units.toFixed(2)}u
    </span>
  )
}

export default function PortfolioKellyPanel() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(false)

  useEffect(() => {
    axios.get('/api/bankroll/portfolio')
      .then(res => {
        setData(res.data)
        setLoading(false)
      })
      .catch(() => {
        setError(true)
        setLoading(false)
      })
  }, [])

  if (loading) return <div style={{ color: '#94a3b8', fontSize: '13px' }}>Loading...</div>
  if (error) return <div style={{ color: '#ef4444', fontSize: '13px' }}>Error loading data</div>
  if (!data) return null

  const bets = data.bets || []
  const totalExposure = data.total_exposure_pct ?? bets.reduce((s, b) => s + (b.portfolio_kelly_units || 0), 0)
  const nearCap = totalExposure >= EXPOSURE_CAP * 0.8
  const overCap = totalExposure >= EXPOSURE_CAP
  const n = data.simultaneous_bets ?? bets.length ?? 1

  return (
    <div style={styles.container}>
      <div style={styles.title}>Portfolio Kelly Sizing</div>
      <div style={styles.explanation}>
        Portfolio Kelly corrects for {n} simultaneous bet{n !== 1 ? 's' : ''} using a sqrt({n}) adjustment,
        preventing over-exposure when multiple edges are active concurrently.
      </div>

      {bets.length === 0 ? (
        <div style={{ color: '#64748b', fontSize: '13px', textAlign: 'center', padding: '12px 0' }}>
          No active bets in portfolio
        </div>
      ) : (
        <table style={styles.table}>
          <thead>
            <tr>
              <th style={styles.th}>Bet</th>
              <th style={styles.th}>Raw Kelly</th>
              <th style={styles.th}>Portfolio Kelly</th>
              <th style={styles.th}>Rec. Units</th>
            </tr>
          </thead>
          <tbody>
            {bets.map((bet, idx) => (
              <tr key={idx}>
                <td style={styles.td}>
                  <div style={{ fontWeight: '600', color: '#e2e8f0', fontSize: '12px' }}>
                    {bet.label || `${bet.home_team} vs ${bet.away_team}`}
                  </div>
                  {bet.bet_type && (
                    <div style={{ fontSize: '10px', color: '#64748b' }}>{bet.bet_type}</div>
                  )}
                </td>
                <td style={styles.td}>{(bet.raw_kelly_pct ?? 0).toFixed(1)}%</td>
                <td style={styles.tdBold}>{(bet.portfolio_kelly_pct ?? 0).toFixed(1)}%</td>
                <td style={styles.td}>{unitsBadge(bet.portfolio_kelly_units ?? 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <div style={{
        ...styles.exposureRow,
        background: overCap ? '#450a0a' : nearCap ? '#422006' : '#0f172a',
        border: `1px solid ${overCap ? '#ef4444' : nearCap ? '#d97706' : '#334155'}`,
      }}>
        <span style={{ color: '#94a3b8', fontSize: '13px' }}>Total exposure</span>
        <span style={{
          fontWeight: '700',
          fontSize: '15px',
          color: overCap ? '#ef4444' : nearCap ? '#fbbf24' : '#22c55e',
        }}>
          {totalExposure.toFixed(1)}% / {EXPOSURE_CAP}% cap
        </span>
      </div>

      {nearCap && (
        <div style={styles.warningText}>
          ⚠ {overCap ? 'Exposure exceeds 10% cap — reduce unit sizes before adding more bets.' : 'Approaching 10% total exposure cap.'}
        </div>
      )}
    </div>
  )
}
