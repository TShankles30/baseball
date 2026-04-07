import React, { useState, useEffect } from 'react'

function formatElapsed(openedAt) {
  if (!openedAt) return '—'
  const seconds = Math.floor((Date.now() - new Date(openedAt).getTime()) / 1000)
  if (seconds < 60) return `${seconds}s ago`
  const minutes = Math.floor(seconds / 60)
  if (minutes < 60) return `${minutes}m ago`
  const hours = Math.floor(minutes / 60)
  return `${hours}h ${minutes % 60}m ago`
}

function formatOdds(odds) {
  if (odds == null) return '—'
  return odds > 0 ? `+${odds}` : String(odds)
}

function edgeColor(edge) {
  if (edge == null) return '#94a3b8'
  if (edge >= 8) return '#22c55e'
  if (edge >= 4) return '#38bdf8'
  if (edge >= 2) return '#eab308'
  return '#94a3b8'
}

const styles = {
  card: {
    background: '#1e293b',
    border: '1px solid #334155',
    borderRadius: '10px',
    padding: '14px 16px',
    marginBottom: '10px',
  },
  topRow: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    marginBottom: '10px',
    gap: '8px',
  },
  matchup: {
    fontWeight: '700',
    fontSize: '14px',
    color: '#e2e8f0',
  },
  subtext: {
    fontSize: '11px',
    color: '#64748b',
    marginTop: '2px',
  },
  urgencyBadge: {
    borderRadius: '5px',
    padding: '3px 8px',
    fontSize: '11px',
    fontWeight: '700',
    letterSpacing: '0.04em',
    flexShrink: 0,
  },
  statsRow: {
    display: 'grid',
    gridTemplateColumns: 'repeat(3, 1fr)',
    gap: '8px',
    marginBottom: '10px',
  },
  statBox: {
    background: '#0f172a',
    borderRadius: '6px',
    padding: '8px 10px',
    textAlign: 'center',
  },
  statLabel: {
    fontSize: '10px',
    color: '#64748b',
    marginBottom: '2px',
    textTransform: 'uppercase',
    letterSpacing: '0.04em',
  },
  statValue: {
    fontSize: '18px',
    fontWeight: '700',
  },
  bottomRow: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '8px',
  },
  timerText: {
    fontSize: '12px',
    color: '#64748b',
    display: 'flex',
    alignItems: 'center',
    gap: '4px',
  },
  lineMoveText: {
    fontSize: '11px',
    color: '#94a3b8',
  },
  betBtn: {
    background: '#4f46e5',
    color: '#fff',
    border: 'none',
    borderRadius: '6px',
    padding: '6px 14px',
    fontSize: '13px',
    fontWeight: '700',
    cursor: 'pointer',
  },
}

export default function OpeningLineAlert({ alert, onBet }) {
  const [elapsed, setElapsed] = useState(() => formatElapsed(alert?.opened_at))

  useEffect(() => {
    const interval = setInterval(() => {
      setElapsed(formatElapsed(alert?.opened_at))
    }, 30000)
    return () => clearInterval(interval)
  }, [alert?.opened_at])

  if (!alert) return null

  const urgency = alert.urgency || 'MEDIUM'
  const urgencyStyle = urgency === 'HIGH'
    ? { background: '#450a0a', color: '#ef4444', border: '1px solid #ef444466' }
    : { background: '#422006', color: '#fbbf24', border: '1px solid #d9770666' }

  const edge = alert.model_edge_pct ?? alert.edge

  return (
    <div style={styles.card}>
      <div style={styles.topRow}>
        <div>
          <div style={styles.matchup}>
            {alert.away_team || '?'} @ {alert.home_team || '?'}
          </div>
          <div style={styles.subtext}>
            {alert.bet_type || 'ML'} · {alert.book || '—'} · {elapsed}
          </div>
        </div>
        <div style={{ ...styles.urgencyBadge, ...urgencyStyle }}>
          {urgency}
        </div>
      </div>

      <div style={styles.statsRow}>
        <div style={styles.statBox}>
          <div style={styles.statLabel}>Opening Odds</div>
          <div style={{ ...styles.statValue, color: '#e2e8f0' }}>
            {formatOdds(alert.opening_odds)}
          </div>
        </div>
        <div style={styles.statBox}>
          <div style={styles.statLabel}>Model Edge</div>
          <div style={{ ...styles.statValue, color: edgeColor(edge) }}>
            {edge != null ? `${edge >= 0 ? '+' : ''}${edge.toFixed(1)}%` : '—'}
          </div>
        </div>
        <div style={styles.statBox}>
          <div style={styles.statLabel}>Predicted Move</div>
          <div style={{ ...styles.statValue, fontSize: '14px', color: '#94a3b8', paddingTop: '2px' }}>
            {alert.predicted_line_move || '—'}
          </div>
        </div>
      </div>

      <div style={styles.bottomRow}>
        <div>
          <div style={styles.timerText}>
            <span style={{
              display: 'inline-block', width: '7px', height: '7px', borderRadius: '50%',
              background: urgency === 'HIGH' ? '#ef4444' : '#eab308',
              animation: 'pulse 1.5s infinite',
            }} />
            Line opened {elapsed}
          </div>
          {alert.predicted_line_move && (
            <div style={styles.lineMoveText}>
              Expected move: {alert.predicted_line_move}
            </div>
          )}
        </div>
        <button
          style={styles.betBtn}
          onClick={() => onBet && onBet({
            gameId: alert.game_id,
            betType: alert.bet_type,
            odds: alert.opening_odds,
            homeTeam: alert.home_team,
            awayTeam: alert.away_team,
          })}
        >
          Bet Now
        </button>
      </div>
    </div>
  )
}
