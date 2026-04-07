import React, { useState } from 'react'
import DataFreshnessBar from './DataFreshnessBar.jsx'
import SHAPPanel from './SHAPPanel.jsx'

const BET_TYPE_LABELS = { ML: 'Moneyline', RL: 'Run Line', 'O/U': 'Total', F5: 'F5' }

function formatOdds(odds) {
  if (odds == null) return '—'
  return odds > 0 ? `+${odds}` : String(odds)
}

function probColor(prob) {
  if (prob >= 0.65) return '#22c55e'
  if (prob >= 0.55) return '#38bdf8'
  if (prob >= 0.45) return '#94a3b8'
  return '#f87171'
}

function edgeColor(edge) {
  if (edge >= 8) return '#22c55e'
  if (edge >= 4) return '#38bdf8'
  if (edge >= 2) return '#eab308'
  return '#94a3b8'
}

const styles = {
  card: {
    background: '#1e293b',
    border: '1px solid #334155',
    borderRadius: '12px',
    padding: '18px 20px',
    marginBottom: '14px',
    position: 'relative',
  },
  topRow: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    marginBottom: '12px',
    gap: '8px',
  },
  teamsBlock: {
    flex: 1,
    minWidth: 0,
  },
  teamsLine: {
    fontWeight: '700',
    fontSize: '15px',
    color: '#e2e8f0',
    whiteSpace: 'nowrap',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
  },
  gameMeta: {
    fontSize: '11px',
    color: '#64748b',
    marginTop: '3px',
  },
  probBlock: {
    textAlign: 'right',
    flexShrink: 0,
  },
  probPct: {
    fontSize: '32px',
    fontWeight: '800',
    lineHeight: 1,
  },
  probLabel: {
    fontSize: '10px',
    color: '#64748b',
    textTransform: 'uppercase',
    letterSpacing: '0.04em',
  },
  ciText: {
    fontSize: '10px',
    color: '#475569',
    marginTop: '2px',
  },
  badgesRow: {
    display: 'flex',
    gap: '6px',
    flexWrap: 'wrap',
    marginBottom: '10px',
  },
  badge: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: '3px',
    padding: '3px 7px',
    borderRadius: '5px',
    fontSize: '10px',
    fontWeight: '700',
    letterSpacing: '0.04em',
  },
  wideCIBadge: {
    background: '#422006',
    color: '#fbbf24',
    border: '1px solid #d9770666',
  },
  paperBadge: {
    background: '#78350f',
    color: '#fde68a',
    border: '1px solid #d9770644',
  },
  valueBetsSection: {
    marginBottom: '12px',
  },
  valueBetsTitle: {
    fontSize: '10px',
    fontWeight: '600',
    color: '#64748b',
    textTransform: 'uppercase',
    letterSpacing: '0.05em',
    marginBottom: '6px',
  },
  valueBetRow: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    padding: '5px 0',
    borderBottom: '1px solid #0f172a',
    flexWrap: 'wrap',
  },
  betTypeTag: {
    background: '#0f172a',
    border: '1px solid #334155',
    borderRadius: '4px',
    padding: '2px 6px',
    fontSize: '11px',
    fontWeight: '600',
    color: '#38bdf8',
    minWidth: '32px',
    textAlign: 'center',
  },
  betLabel: {
    fontSize: '12px',
    color: '#cbd5e1',
    flex: 1,
    minWidth: 0,
  },
  edgePct: {
    fontSize: '12px',
    fontWeight: '700',
  },
  unitsTag: {
    background: '#1e3a5f',
    color: '#93c5fd',
    borderRadius: '4px',
    padding: '2px 6px',
    fontSize: '10px',
    fontWeight: '600',
  },
  bottomRow: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '8px',
    marginTop: '12px',
    flexWrap: 'wrap',
  },
  actionRow: {
    display: 'flex',
    gap: '8px',
  },
  whyBtn: {
    background: '#3730a3',
    color: '#c7d2fe',
    border: '1px solid #4f46e5',
    borderRadius: '6px',
    padding: '6px 12px',
    fontSize: '12px',
    fontWeight: '600',
    cursor: 'pointer',
  },
  whyBtnActive: {
    background: '#4f46e5',
    color: '#fff',
    border: '1px solid #818cf8',
    borderRadius: '6px',
    padding: '6px 12px',
    fontSize: '12px',
    fontWeight: '600',
    cursor: 'pointer',
  },
  betBtn: {
    background: '#16a34a',
    color: '#fff',
    border: 'none',
    borderRadius: '6px',
    padding: '6px 14px',
    fontSize: '12px',
    fontWeight: '700',
    cursor: 'pointer',
  },
  reporters: {
    fontSize: '10px',
    color: '#475569',
    marginTop: '4px',
  },
}

export default function GameCard({ game, onBet }) {
  const [shapOpen, setShapOpen] = useState(false)

  if (!game) return null

  const homeWinProb = game.home_win_probability ?? game.home_win_prob ?? 0.5
  const ciLow = game.ci_low ?? (homeWinProb - 0.05)
  const ciHigh = game.ci_high ?? (homeWinProb + 0.05)
  const ciWidth = ciHigh - ciLow
  const isWideCI = ciWidth > 0.15
  const isPaper = game.paper_trading === true
  const valueBets = game.value_bets || []

  const gameTime = game.game_time
    ? new Date(game.game_time).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    : game.time || '—'

  const homeReporter = game.home_reporter || game.home_beat_reporter
  const awayReporter = game.away_reporter || game.away_beat_reporter

  return (
    <div style={styles.card}>
      {/* Top row */}
      <div style={styles.topRow}>
        <div style={styles.teamsBlock}>
          <div style={styles.teamsLine}>
            {game.away_team || 'Away'} @ {game.home_team || 'Home'}
          </div>
          <div style={styles.gameMeta}>
            {gameTime}
            {game.venue ? ` · ${game.venue}` : ''}
          </div>
          {(homeReporter || awayReporter) && (
            <div style={styles.reporters}>
              {homeReporter && <span>Home beat: {homeReporter}</span>}
              {homeReporter && awayReporter && <span> · </span>}
              {awayReporter && <span>Away beat: {awayReporter}</span>}
            </div>
          )}
        </div>
        <div style={styles.probBlock}>
          <div style={{ ...styles.probPct, color: probColor(homeWinProb) }}>
            {(homeWinProb * 100).toFixed(0)}%
          </div>
          <div style={styles.probLabel}>{game.home_team || 'Home'} win</div>
          <div style={styles.ciText}>
            CI: {(ciLow * 100).toFixed(0)}–{(ciHigh * 100).toFixed(0)}%
          </div>
        </div>
      </div>

      {/* Badges */}
      {(isWideCI || isPaper) && (
        <div style={styles.badgesRow}>
          {isWideCI && (
            <span style={{ ...styles.badge, ...styles.wideCIBadge }}>
              ⚠ Wide CI
            </span>
          )}
          {isPaper && (
            <span style={{ ...styles.badge, ...styles.paperBadge }}>
              PAPER
            </span>
          )}
        </div>
      )}

      {/* Value bets */}
      {valueBets.length > 0 && (
        <div style={styles.valueBetsSection}>
          <div style={styles.valueBetsTitle}>Value Bets</div>
          {valueBets.map((bet, idx) => (
            <div key={idx} style={styles.valueBetRow}>
              <span style={styles.betTypeTag}>{bet.type || bet.bet_type || '?'}</span>
              <span style={styles.betLabel}>
                {bet.label || bet.direction || BET_TYPE_LABELS[bet.type] || bet.type}
                {bet.odds != null && (
                  <span style={{ color: '#64748b' }}> · {formatOdds(bet.odds)}</span>
                )}
              </span>
              <span style={{ ...styles.edgePct, color: edgeColor(bet.edge_pct ?? bet.edge ?? 0) }}>
                {(bet.edge_pct ?? bet.edge ?? 0) >= 0 ? '+' : ''}{(bet.edge_pct ?? bet.edge ?? 0).toFixed(1)}%
              </span>
              <span style={styles.unitsTag}>
                {(bet.recommended_units ?? bet.units ?? 1).toFixed(1)}u
              </span>
            </div>
          ))}
        </div>
      )}

      {/* Data freshness */}
      {game.data_as_of && (
        <div style={{ marginBottom: '10px' }}>
          <DataFreshnessBar dataAsOf={game.data_as_of} />
        </div>
      )}

      {/* Actions */}
      <div style={styles.bottomRow}>
        <div style={styles.actionRow}>
          <button
            style={shapOpen ? styles.whyBtnActive : styles.whyBtn}
            onClick={() => setShapOpen(v => !v)}
          >
            {shapOpen ? 'Hide explanation' : 'Why this prediction?'}
          </button>
          <button
            style={styles.betBtn}
            onClick={() => onBet && onBet({
              gameId: game.game_id || game.id,
              betType: valueBets[0]?.type || 'ML',
              odds: valueBets[0]?.odds,
              homeTeam: game.home_team,
              awayTeam: game.away_team,
            })}
          >
            Bet
          </button>
        </div>
      </div>

      {/* SHAP panel */}
      <SHAPPanel gameId={game.game_id || game.id} isExpanded={shapOpen} />
    </div>
  )
}
