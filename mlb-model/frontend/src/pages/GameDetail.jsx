import { useState, useEffect } from 'react';
import { useParams } from 'react-router-dom';
import axios from 'axios';
import SHAPPanel from '../components/SHAPPanel';
import DataFreshnessBar from '../components/DataFreshnessBar';
import BetModal from '../components/BetModal';
import { LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer } from 'recharts';

export default function GameDetail() {
  const { gameId } = useParams();
  const [game, setGame] = useState(null);
  const [kprops, setKprops] = useState(null);
  const [betModal, setBetModal] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!gameId) return;
    Promise.all([
      axios.get(`/api/game/${gameId}`).catch(() => ({ data: null })),
      axios.get(`/api/kprops/${gameId}`).catch(() => ({ data: null })),
    ]).then(([gameResp, kpropsResp]) => {
      setGame(gameResp.data);
      setKprops(kpropsResp.data);
      setLoading(false);
    });
  }, [gameId]);

  const s = {
    container: { maxWidth: 900, margin: '0 auto', padding: '20px 16px' },
    header: { background: '#1e293b', color: '#fff', padding: '20px 24px', borderRadius: 8, marginBottom: 20 },
    teams: { fontSize: 24, fontWeight: 700, marginBottom: 8 },
    prob: { fontSize: 40, fontWeight: 800, color: '#6366f1' },
    section: { background: '#fff', border: '1px solid #e5e7eb', borderRadius: 8, padding: 20, marginBottom: 16 },
    sectionTitle: { fontSize: 16, fontWeight: 700, marginBottom: 12, color: '#374151' },
    badge: (color) => ({ background: color, color: '#fff', padding: '2px 8px', borderRadius: 4, fontSize: 12, marginRight: 6, display: 'inline-block' }),
    betRow: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '8px 0', borderBottom: '1px solid #f3f4f6' },
    betBtn: { background: '#6366f1', color: '#fff', border: 'none', padding: '6px 14px', borderRadius: 6, cursor: 'pointer', fontSize: 13 },
    reporter: { fontSize: 13, color: '#6b7280', marginBottom: 4 },
  };

  if (loading) return <div style={s.container}>Loading game detail...</div>;
  if (!game) return <div style={s.container}><span style={{color:'red'}}>Game not found.</span></div>;

  const homeProb = game.home_win_prob ? (game.home_win_prob * 100).toFixed(1) : '—';
  const ci = game.confidence_interval || {};

  return (
    <div style={s.container}>
      {/* Header */}
      <div style={s.header}>
        <div style={s.teams}>{game.away_team} @ {game.home_team}</div>
        <div style={{ fontSize: 14, color: '#94a3b8', marginBottom: 12 }}>
          {game.game_datetime || game.game_date} · {game.venue || ''}
        </div>
        <div style={{ display: 'flex', gap: 32, alignItems: 'center' }}>
          <div>
            <div style={{ fontSize: 12, color: '#94a3b8' }}>Home Win Prob</div>
            <div style={s.prob}>{homeProb}%</div>
          </div>
          {ci.lower && ci.upper && (
            <div>
              <div style={{ fontSize: 12, color: '#94a3b8' }}>95% CI</div>
              <div style={{ fontSize: 18, color: '#e2e8f0' }}>
                {(ci.lower * 100).toFixed(1)}% – {(ci.upper * 100).toFixed(1)}%
              </div>
            </div>
          )}
          {game.wide_ci_flag && (
            <span style={s.badge('#f59e0b')}>Wide CI</span>
          )}
        </div>
      </div>

      {/* Data freshness */}
      <div style={s.section}>
        <div style={s.sectionTitle}>Data Freshness</div>
        <DataFreshnessBar freshness={game.data_as_of || game.data_freshness} />
        {game.any_critical_data_stale ? (
          <div style={{ background: '#fef3c7', color: '#92400e', padding: '8px 12px', borderRadius: 6, marginTop: 8, fontSize: 13 }}>
            ⚠ One or more critical data sources are stale. Confidence intervals widened.
          </div>
        ) : null}
      </div>

      {/* Value bets */}
      {game.value_bets && game.value_bets.length > 0 && (
        <div style={s.section}>
          <div style={s.sectionTitle}>Value Bets</div>
          {game.value_bets.map((bet, i) => (
            <div key={i} style={s.betRow}>
              <div>
                <span style={s.badge(bet.edge > 0.05 ? '#10b981' : '#6366f1')}>{bet.bet_type?.toUpperCase()}</span>
                <span style={{ fontSize: 14, fontWeight: 600 }}>{bet.edge ? `+${(bet.edge*100).toFixed(1)}% edge` : ''}</span>
              </div>
              <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
                <span style={{ fontSize: 13, color: '#6b7280' }}>{bet.recommended_units?.toFixed(2)} units</span>
                <button style={s.betBtn} onClick={() => setBetModal({
                  gameId: game.game_id, betType: bet.bet_type,
                  odds: bet.odds, homeTeam: game.home_team, awayTeam: game.away_team
                })}>Bet</button>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* SHAP explanation (always expanded on detail page) */}
      <div style={s.section}>
        <div style={s.sectionTitle}>Why This Prediction?</div>
        <SHAPPanel gameId={gameId} isExpanded={true} />
      </div>

      {/* K Props */}
      {kprops && (
        <div style={s.section}>
          <div style={s.sectionTitle}>Strikeout Props</div>
          <div style={{ fontSize: 14, color: '#374151', marginBottom: 8 }}>
            Combined K lambda: <strong>{kprops.combined_lambda}</strong>
          </div>
          {kprops.value_bets && kprops.value_bets.length > 0 ? (
            kprops.value_bets.map((kb, i) => (
              <div key={i} style={s.betRow}>
                <span>{kb.bet_type} {kb.k_line} @ {kb.book}</span>
                <span style={{ color: kb.edge > 0 ? '#10b981' : '#ef4444', fontWeight: 700 }}>
                  {(kb.edge * 100).toFixed(1)}% edge
                </span>
              </div>
            ))
          ) : <div style={{ color: '#9ca3af', fontSize: 13 }}>No K prop value bets found.</div>}
        </div>
      )}

      {/* Beat reporters */}
      <div style={s.section}>
        <div style={s.sectionTitle}>Beat Reporter Intel</div>
        <div style={{ fontSize: 13, color: '#374151', marginBottom: 8 }}>
          Monitor these accounts for pre-official injury/lineup news (30-90 min lead on MLB feed):
        </div>
        <div style={{ fontStyle: 'italic', color: '#6b7280', fontSize: 12 }}>
          See data/reference/beat_reporters.csv for full reporter list.
          Official injury feed lags beat reporters by 30-90 minutes.
        </div>
      </div>

      {betModal && <BetModal isOpen={true} onClose={() => setBetModal(null)} prefill={betModal} />}
    </div>
  );
}
