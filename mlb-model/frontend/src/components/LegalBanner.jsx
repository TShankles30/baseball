import React, { useState, useEffect } from 'react'

const DISMISS_KEY = 'legal_banner_dismissed_at'
const REDISPLAY_HOURS = 24

const styles = {
  banner: {
    background: '#92400e',
    borderBottom: '2px solid #d97706',
    color: '#fef3c7',
    padding: '12px 48px 12px 16px',
    fontSize: '13px',
    lineHeight: '1.6',
    position: 'relative',
  },
  title: {
    fontWeight: '700',
    fontSize: '14px',
    color: '#fbbf24',
    marginBottom: '6px',
  },
  item: {
    marginBottom: '4px',
    paddingLeft: '12px',
    borderLeft: '2px solid #d97706',
    marginLeft: '4px',
  },
  closeBtn: {
    position: 'absolute',
    top: '12px',
    right: '12px',
    background: 'rgba(255,255,255,0.15)',
    border: '1px solid rgba(255,255,255,0.3)',
    color: '#fef3c7',
    borderRadius: '4px',
    width: '28px',
    height: '28px',
    cursor: 'pointer',
    fontSize: '16px',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    flexShrink: 0,
  },
  note: {
    marginTop: '6px',
    fontStyle: 'italic',
    color: '#fcd34d',
    fontSize: '12px',
  },
}

export default function LegalBanner() {
  const [visible, setVisible] = useState(false)

  useEffect(() => {
    const dismissedAt = localStorage.getItem(DISMISS_KEY)
    if (!dismissedAt) {
      setVisible(true)
      return
    }
    const elapsed = Date.now() - parseInt(dismissedAt, 10)
    if (elapsed > REDISPLAY_HOURS * 60 * 60 * 1000) {
      setVisible(true)
    }
  }, [])

  const handleDismiss = () => {
    localStorage.setItem(DISMISS_KEY, String(Date.now()))
    setVisible(false)
  }

  if (!visible) return null

  return (
    <div style={styles.banner}>
      <button style={styles.closeBtn} onClick={handleDismiss} title="Dismiss for 24 hours">✕</button>
      <div style={styles.title}>⚠ Legal Disclaimer — Please Read</div>

      <div style={styles.item}>
        <strong>Alabama residents:</strong> Sports betting is not legal in Alabama. This tool is for informational and educational purposes only. Do not place real-money wagers if you reside in Alabama.
      </div>
      <div style={styles.item}>
        <strong>Tennessee proximity:</strong> If you are near the Tennessee border, DraftKings, FanDuel, and BetMGM operate statewide in Tennessee. Geo-location requirements apply — verify you are within state lines before wagering.
      </div>
      <div style={styles.item}>
        <strong>Offshore sportsbooks:</strong> Use of offshore books carries significant risk including: withdrawal delays or denials, sudden account closure or limits, uncertain regulatory recourse, and ambiguous tax treatment. Stick to licensed US operators where available.
      </div>
      <div style={styles.item}>
        <strong>Paper trading requirement:</strong> A minimum of 4 weeks of paper trading (simulated bets, no real money) is required before going live. The model's readiness checklist must be fully satisfied. Skipping this step significantly increases financial risk.
      </div>
      <div style={styles.item}>
        <strong>No guarantee of profit:</strong> Sports betting involves substantial risk of loss. Past model performance does not guarantee future results. Only bet what you can afford to lose.
      </div>
      <div style={styles.note}>This banner reappears every 24 hours as a reminder. It cannot be permanently hidden.</div>
    </div>
  )
}
