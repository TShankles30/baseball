import React, { useState, useEffect } from 'react'
import axios from 'axios'

const SIGNIFICANCE_TARGET = 500

function getBarColor(count) {
  if (count >= 400) return '#22c55e'
  if (count >= 250) return '#eab308'
  return '#64748b'
}

const styles = {
  container: {
    background: '#1e293b',
    border: '1px solid #334155',
    borderRadius: '8px',
    padding: '14px 16px',
  },
  label: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: '8px',
    fontSize: '13px',
    color: '#94a3b8',
  },
  count: {
    fontWeight: '700',
    color: '#e2e8f0',
    fontSize: '14px',
  },
  trackOuter: {
    width: '100%',
    height: '10px',
    background: '#0f172a',
    borderRadius: '999px',
    overflow: 'hidden',
  },
  milestones: {
    display: 'flex',
    justifyContent: 'space-between',
    marginTop: '4px',
    fontSize: '10px',
    color: '#475569',
  },
  statusLabel: {
    marginTop: '6px',
    fontSize: '11px',
    fontWeight: '600',
  },
}

export default function StatProgressBar() {
  const [count, setCount] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(false)

  useEffect(() => {
    axios.get('/api/bets')
      .then(res => {
        const bets = res.data?.bets || res.data || []
        const settled = Array.isArray(bets)
          ? bets.filter(b => b.result && b.result !== 'PENDING').length
          : (res.data?.settled_count || 0)
        setCount(settled)
        setLoading(false)
      })
      .catch(() => {
        setError(true)
        setLoading(false)
      })
  }, [])

  if (loading) return <div style={{ color: '#94a3b8', fontSize: '13px' }}>Loading...</div>
  if (error) return <div style={{ color: '#ef4444', fontSize: '13px' }}>Error loading data</div>

  const pct = Math.min(100, ((count || 0) / SIGNIFICANCE_TARGET) * 100)
  const barColor = getBarColor(count || 0)

  let statusText = 'Accumulating sample size...'
  let statusColor = '#64748b'
  if ((count || 0) >= 400) {
    statusText = 'Approaching statistical significance'
    statusColor = '#22c55e'
  } else if ((count || 0) >= 250) {
    statusText = 'Halfway to significance'
    statusColor = '#eab308'
  }

  return (
    <div style={styles.container}>
      <div style={styles.label}>
        <span>Bets toward significance</span>
        <span style={styles.count}>{count || 0} / {SIGNIFICANCE_TARGET}</span>
      </div>
      <div style={styles.trackOuter}>
        <div
          style={{
            height: '100%',
            width: `${pct}%`,
            background: barColor,
            borderRadius: '999px',
            transition: 'width 0.8s ease',
          }}
        />
      </div>
      <div style={styles.milestones}>
        <span>0</span>
        <span>250</span>
        <span>400</span>
        <span>500</span>
      </div>
      <div style={{ ...styles.statusLabel, color: statusColor }}>{statusText}</div>
    </div>
  )
}
