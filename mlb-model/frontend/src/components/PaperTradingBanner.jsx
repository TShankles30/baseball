import React, { useState, useEffect } from 'react'
import { Link } from 'react-router-dom'
import axios from 'axios'

const styles = {
  banner: {
    background: '#d97706',
    color: '#fff',
    padding: '12px 24px',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    gap: '12px',
    borderRadius: '8px',
    marginBottom: '20px',
    fontWeight: '600',
    fontSize: '15px',
  },
  icon: {
    fontSize: '20px',
  },
  link: {
    color: '#fff',
    textDecoration: 'underline',
    fontWeight: '700',
  },
}

export default function PaperTradingBanner() {
  const [paperMode, setPaperMode] = useState(false)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    axios.get('/api/paper/status')
      .then(res => {
        setPaperMode(res.data?.paper_trading_mode === true)
      })
      .catch(() => {})
      .finally(() => setLoading(false))
  }, [])

  if (loading || !paperMode) return null

  return (
    <div style={styles.banner}>
      <span style={styles.icon}>📋</span>
      <span>
        You are in <strong>PAPER TRADING MODE</strong>. No real money is at risk.{' '}
        <Link to="/paper-trading" style={styles.link}>Go to Paper Trading page</Link> when ready to review readiness.
      </span>
    </div>
  )
}
