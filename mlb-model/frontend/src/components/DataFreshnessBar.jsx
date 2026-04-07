import React, { useState } from 'react'

const MAX_AGE_MINUTES = {
  lineups: 60,
  odds: 30,
  injuries: 120,
  xfip: 1440,
  statcast: 1440,
}

const DATA_LABELS = {
  lineups: 'Lineups',
  odds: 'Odds',
  injuries: 'Injuries',
  xfip: 'xFIP',
  statcast: 'Statcast',
}

function getStatus(key, dataAsOf) {
  if (!dataAsOf || !dataAsOf[key]) return 'unknown'
  const ts = new Date(dataAsOf[key]).getTime()
  const ageMinutes = (Date.now() - ts) / 60000
  const max = MAX_AGE_MINUTES[key] || 60
  if (ageMinutes > max) return 'red'
  if (ageMinutes > max * 0.5) return 'yellow'
  return 'green'
}

function formatTimestamp(ts) {
  if (!ts) return 'Unknown'
  const d = new Date(ts)
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) +
    ' ' + d.toLocaleDateString([], { month: 'short', day: 'numeric' })
}

const STATUS_COLORS = {
  green: '#22c55e',
  yellow: '#eab308',
  red: '#ef4444',
  unknown: '#64748b',
}

const styles = {
  container: {
    display: 'flex',
    gap: '8px',
    flexWrap: 'wrap',
    alignItems: 'center',
  },
  label: {
    fontSize: '12px',
    color: '#94a3b8',
    marginRight: '4px',
  },
  indicator: {
    display: 'flex',
    alignItems: 'center',
    gap: '4px',
    padding: '3px 8px',
    borderRadius: '12px',
    background: '#1e293b',
    border: '1px solid #334155',
    cursor: 'pointer',
    position: 'relative',
  },
  dot: {
    width: '8px',
    height: '8px',
    borderRadius: '50%',
    flexShrink: 0,
  },
  text: {
    fontSize: '11px',
    color: '#94a3b8',
  },
  tooltip: {
    position: 'absolute',
    bottom: 'calc(100% + 6px)',
    left: '50%',
    transform: 'translateX(-50%)',
    background: '#0f172a',
    border: '1px solid #334155',
    borderRadius: '6px',
    padding: '6px 10px',
    fontSize: '11px',
    color: '#e2e8f0',
    whiteSpace: 'nowrap',
    zIndex: 200,
    pointerEvents: 'none',
  },
}

function Indicator({ name, status, timestamp }) {
  const [hover, setHover] = useState(false)
  return (
    <div
      style={styles.indicator}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
    >
      <div style={{ ...styles.dot, background: STATUS_COLORS[status] }} />
      <span style={styles.text}>{DATA_LABELS[name] || name}</span>
      {hover && (
        <div style={styles.tooltip}>
          {DATA_LABELS[name]}: {formatTimestamp(timestamp)}
          {status === 'red' && ' — STALE'}
          {status === 'yellow' && ' — Getting stale'}
          {status === 'green' && ' — Fresh'}
        </div>
      )}
    </div>
  )
}

export default function DataFreshnessBar({ dataAsOf }) {
  const keys = Object.keys(MAX_AGE_MINUTES)

  return (
    <div style={styles.container}>
      <span style={styles.label}>Data:</span>
      {keys.map(key => (
        <Indicator
          key={key}
          name={key}
          status={getStatus(key, dataAsOf)}
          timestamp={dataAsOf?.[key]}
        />
      ))}
    </div>
  )
}
