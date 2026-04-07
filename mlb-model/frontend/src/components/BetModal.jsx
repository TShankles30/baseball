import React, { useState, useEffect } from 'react'
import axios from 'axios'

const BET_TYPES = ['ML', 'RL', 'Over', 'Under', 'F5 ML', 'F5 RL', 'F5 Over', 'F5 Under', 'K Over', 'K Under']
const BOOKS = ['DraftKings', 'FanDuel', 'BetMGM', 'Caesars', 'PointsBet', 'BetRivers', 'Hard Rock', 'ESPN Bet', 'Other']

const styles = {
  overlay: {
    position: 'fixed',
    inset: 0,
    background: 'rgba(0,0,0,0.7)',
    zIndex: 1000,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    padding: '16px',
  },
  modal: {
    background: '#1e293b',
    border: '1px solid #334155',
    borderRadius: '12px',
    padding: '24px',
    width: '100%',
    maxWidth: '460px',
    position: 'relative',
  },
  header: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: '20px',
  },
  title: {
    fontSize: '18px',
    fontWeight: '700',
    color: '#e2e8f0',
  },
  closeBtn: {
    background: 'rgba(255,255,255,0.08)',
    border: '1px solid #334155',
    color: '#94a3b8',
    borderRadius: '6px',
    width: '30px',
    height: '30px',
    cursor: 'pointer',
    fontSize: '16px',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
  },
  paperBadge: {
    background: '#d97706',
    color: '#fff',
    borderRadius: '6px',
    padding: '4px 10px',
    fontSize: '11px',
    fontWeight: '700',
    letterSpacing: '0.05em',
    marginBottom: '14px',
    display: 'inline-block',
  },
  group: {
    marginBottom: '14px',
  },
  label: {
    display: 'block',
    fontSize: '12px',
    fontWeight: '600',
    color: '#94a3b8',
    marginBottom: '5px',
    textTransform: 'uppercase',
    letterSpacing: '0.04em',
  },
  input: {
    width: '100%',
    background: '#0f172a',
    border: '1px solid #334155',
    borderRadius: '6px',
    color: '#e2e8f0',
    padding: '8px 10px',
    fontSize: '14px',
    outline: 'none',
    boxSizing: 'border-box',
  },
  select: {
    width: '100%',
    background: '#0f172a',
    border: '1px solid #334155',
    borderRadius: '6px',
    color: '#e2e8f0',
    padding: '8px 10px',
    fontSize: '14px',
    outline: 'none',
    boxSizing: 'border-box',
    cursor: 'pointer',
  },
  row2: {
    display: 'grid',
    gridTemplateColumns: '1fr 1fr',
    gap: '12px',
    marginBottom: '14px',
  },
  kellyBox: {
    background: '#0f172a',
    border: '1px solid #1d4ed8',
    borderRadius: '6px',
    padding: '10px 12px',
    marginBottom: '16px',
    fontSize: '12px',
    color: '#93c5fd',
    lineHeight: '1.5',
  },
  submitBtn: {
    width: '100%',
    padding: '10px',
    background: '#4f46e5',
    color: '#fff',
    border: 'none',
    borderRadius: '8px',
    fontSize: '15px',
    fontWeight: '700',
    cursor: 'pointer',
  },
  submitBtnDisabled: {
    width: '100%',
    padding: '10px',
    background: '#334155',
    color: '#64748b',
    border: 'none',
    borderRadius: '8px',
    fontSize: '15px',
    fontWeight: '700',
    cursor: 'not-allowed',
  },
  successMsg: {
    color: '#22c55e',
    fontWeight: '600',
    fontSize: '14px',
    textAlign: 'center',
    marginTop: '10px',
  },
  errorMsg: {
    color: '#ef4444',
    fontSize: '13px',
    marginTop: '8px',
    textAlign: 'center',
  },
}

export default function BetModal({ isOpen, onClose, prefill = {} }) {
  const [paperMode, setPaperMode] = useState(false)
  const [betType, setBetType] = useState(prefill.betType || 'ML')
  const [direction, setDirection] = useState(prefill.homeTeam || '')
  const [odds, setOdds] = useState(prefill.odds != null ? String(prefill.odds) : '')
  const [units, setUnits] = useState('1')
  const [book, setBook] = useState('DraftKings')
  const [kellyRec, setKellyRec] = useState(null)
  const [submitting, setSubmitting] = useState(false)
  const [success, setSuccess] = useState(false)
  const [submitError, setSubmitError] = useState(null)

  useEffect(() => {
    axios.get('/api/paper/status')
      .then(res => setPaperMode(res.data?.paper_trading_mode === true))
      .catch(() => {})
  }, [])

  useEffect(() => {
    if (!prefill.gameId || !betType) return
    axios.get(`/api/bankroll/portfolio?gameId=${prefill.gameId}&betType=${betType}`)
      .then(res => {
        const match = (res.data?.bets || []).find(b => b.bet_type === betType)
        if (match) setKellyRec(match)
        else if (res.data?.recommended_units) setKellyRec({ portfolio_kelly_units: res.data.recommended_units })
      })
      .catch(() => {})
  }, [prefill.gameId, betType])

  // reset on open
  useEffect(() => {
    if (isOpen) {
      setBetType(prefill.betType || 'ML')
      setDirection(prefill.homeTeam || '')
      setOdds(prefill.odds != null ? String(prefill.odds) : '')
      setUnits('1')
      setBook('DraftKings')
      setSuccess(false)
      setSubmitError(null)
    }
  }, [isOpen])

  if (!isOpen) return null

  const gameLabel = prefill.homeTeam && prefill.awayTeam
    ? `${prefill.awayTeam} @ ${prefill.homeTeam}`
    : prefill.gameId || '—'

  const canSubmit = betType && direction && odds && units && book && !submitting

  const handleSubmit = async () => {
    if (!canSubmit) return
    setSubmitting(true)
    setSubmitError(null)
    try {
      await axios.post('/api/bets/log', {
        game_id: prefill.gameId,
        bet_type: betType,
        direction,
        odds: parseFloat(odds),
        units: parseFloat(units),
        book,
        paper: paperMode,
      })
      setSuccess(true)
      setTimeout(() => onClose(), 1200)
    } catch {
      setSubmitError('Failed to log bet. Please try again.')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div style={styles.overlay} onClick={e => { if (e.target === e.currentTarget) onClose() }}>
      <div style={styles.modal}>
        <div style={styles.header}>
          <div style={styles.title}>Log Bet</div>
          <button style={styles.closeBtn} onClick={onClose}>✕</button>
        </div>

        {paperMode && (
          <div style={styles.paperBadge}>PAPER TRADING — No real money</div>
        )}

        <div style={styles.group}>
          <label style={styles.label}>Game</label>
          <div style={{ ...styles.input, color: '#94a3b8', cursor: 'default' }}>{gameLabel}</div>
        </div>

        <div style={styles.row2}>
          <div>
            <label style={styles.label}>Bet Type</label>
            <select style={styles.select} value={betType} onChange={e => setBetType(e.target.value)}>
              {BET_TYPES.map(t => <option key={t} value={t}>{t}</option>)}
            </select>
          </div>
          <div>
            <label style={styles.label}>Team / Direction</label>
            <input
              style={styles.input}
              value={direction}
              onChange={e => setDirection(e.target.value)}
              placeholder={prefill.homeTeam || 'e.g. Yankees'}
            />
          </div>
        </div>

        <div style={styles.row2}>
          <div>
            <label style={styles.label}>Odds (American)</label>
            <input
              style={styles.input}
              type="number"
              value={odds}
              onChange={e => setOdds(e.target.value)}
              placeholder="-110"
            />
          </div>
          <div>
            <label style={styles.label}>Units</label>
            <input
              style={styles.input}
              type="number"
              min="0.1"
              step="0.1"
              value={units}
              onChange={e => setUnits(e.target.value)}
              placeholder="1.0"
            />
          </div>
        </div>

        <div style={styles.group}>
          <label style={styles.label}>Sportsbook</label>
          <select style={styles.select} value={book} onChange={e => setBook(e.target.value)}>
            {BOOKS.map(b => <option key={b} value={b}>{b}</option>)}
          </select>
        </div>

        {kellyRec && (
          <div style={styles.kellyBox}>
            <strong style={{ color: '#60a5fa' }}>Portfolio Kelly Recommendation:</strong>{' '}
            {kellyRec.portfolio_kelly_units != null
              ? `${kellyRec.portfolio_kelly_units.toFixed(2)} units`
              : '—'}
            {kellyRec.portfolio_kelly_pct != null && (
              <span style={{ color: '#64748b' }}> ({kellyRec.portfolio_kelly_pct.toFixed(1)}% of bankroll)</span>
            )}
          </div>
        )}

        <button
          style={canSubmit ? styles.submitBtn : styles.submitBtnDisabled}
          onClick={handleSubmit}
          disabled={!canSubmit}
        >
          {submitting ? 'Logging...' : success ? 'Logged!' : paperMode ? 'Log Paper Bet' : 'Log Bet'}
        </button>

        {success && <div style={styles.successMsg}>Bet logged successfully!</div>}
        {submitError && <div style={styles.errorMsg}>{submitError}</div>}
      </div>
    </div>
  )
}
