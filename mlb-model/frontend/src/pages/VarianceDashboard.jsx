import { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import axios from 'axios';
import { AreaChart, Area, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer } from 'recharts';

export default function VarianceDashboard() {
  const [sim, setSim] = useState(null);
  const [params, setParams] = useState({ win_rate: 54, n_bets: 200, units_per_bet: 1 });
  const [loading, setLoading] = useState(false);

  const runSim = () => {
    setLoading(true);
    axios.get('/api/variance/simulate', {
      params: { win_rate: params.win_rate / 100, n_bets: params.n_bets, units_per_bet: params.units_per_bet }
    }).then(r => { setSim(r.data); setLoading(false); }).catch(() => setLoading(false));
  };

  useEffect(() => { runSim(); }, []);

  const s = {
    container: { maxWidth: 900, margin: '0 auto', padding: '20px 16px' },
    card: { background: '#fff', border: '1px solid #e5e7eb', borderRadius: 8, padding: 24, marginBottom: 16 },
    title: { fontSize: 18, fontWeight: 700, marginBottom: 16, color: '#1e293b' },
    formRow: { display: 'flex', gap: 16, marginBottom: 16, flexWrap: 'wrap', alignItems: 'flex-end' },
    label: { fontSize: 13, color: '#374151', marginBottom: 4, display: 'block' },
    input: { padding: '8px 12px', border: '1px solid #d1d5db', borderRadius: 6, fontSize: 15, width: 120 },
    btn: { background: '#6366f1', color: '#fff', border: 'none', padding: '10px 20px', borderRadius: 6, cursor: 'pointer', fontSize: 14 },
    statsGrid: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 12, marginBottom: 16 },
    statCard: (color) => ({ background: color, borderRadius: 8, padding: '14px 18px', textAlign: 'center' }),
    statValue: { fontSize: 22, fontWeight: 800, marginBottom: 4 },
    statLabel: { fontSize: 11, opacity: 0.8 },
    link: { color: '#6366f1', fontSize: 14, textDecoration: 'none', fontWeight: 600 },
    infoBox: { background: '#fef9c3', border: '1px solid #fde68a', borderRadius: 8, padding: 16, fontSize: 13, color: '#713f12', marginBottom: 16 },
  };

  // Build fan chart data using normal approximation
  const fanData = sim ? Array.from({ length: sim.n_bets || 200 }, (_, i) => {
    const n = i + 1;
    const pct = params.win_rate / 100;
    const unitSize = params.units_per_bet;
    const mean = n * (pct * unitSize - (1 - pct) * unitSize * 1.1);
    const std = Math.sqrt(n) * unitSize * 1.05;
    return {
      bet: n,
      p5: +(mean - 1.645 * std).toFixed(2),
      p50: +mean.toFixed(2),
      p95: +(mean + 1.645 * std).toFixed(2),
    };
  }) : [];

  return (
    <div style={s.container}>
      <h2 style={{ marginBottom: 4 }}>Variance Dashboard</h2>
      <p style={{ color: '#6b7280', fontSize: 14, marginBottom: 20 }}>
        Expected variance for your betting sample. Normal losing streaks are part of a positive EV strategy.
      </p>

      <div style={s.infoBox}>
        <strong>Why variance matters:</strong> Even with a 54% win rate and 3% edge, you will experience 10+ bet
        losing streaks. The simulator shows the expected range. Don't abandon the model during normal variance.
      </div>

      {/* Controls */}
      <div style={s.card}>
        <div style={s.formRow}>
          <div>
            <label style={s.label}>Win Rate (%)</label>
            <input style={s.input} type="number" value={params.win_rate}
              onChange={e => setParams(p => ({...p, win_rate: e.target.value}))} />
          </div>
          <div>
            <label style={s.label}>Number of Bets</label>
            <input style={s.input} type="number" value={params.n_bets}
              onChange={e => setParams(p => ({...p, n_bets: e.target.value}))} />
          </div>
          <div>
            <label style={s.label}>Units per Bet</label>
            <input style={s.input} type="number" step="0.1" value={params.units_per_bet}
              onChange={e => setParams(p => ({...p, units_per_bet: e.target.value}))} />
          </div>
          <button style={s.btn} onClick={runSim} disabled={loading}>{loading ? 'Running...' : 'Simulate'}</button>
        </div>
      </div>

      {sim && (
        <>
          {/* Key stats */}
          <div style={s.statsGrid}>
            <div style={s.statCard('#fef3c7')}>
              <div style={s.statValue}>{sim.prob_losing_streak_10 != null ? `${(sim.prob_losing_streak_10 * 100).toFixed(0)}%` : '—'}</div>
              <div style={s.statLabel}>Prob of 10+ Game Losing Streak</div>
            </div>
            <div style={s.statCard('#fee2e2')}>
              <div style={s.statValue}>{sim.expected_max_drawdown_pct != null ? `${(sim.expected_max_drawdown_pct * 100).toFixed(0)}%` : '—'}</div>
              <div style={s.statLabel}>Expected Max Drawdown</div>
            </div>
            <div style={s.statCard('#d1fae5')}>
              <div style={s.statValue}>{sim.p50_bankroll_change != null ? `${sim.p50_bankroll_change > 0 ? '+' : ''}${sim.p50_bankroll_change?.toFixed(1)}u` : '—'}</div>
              <div style={s.statLabel}>Median Profit (units)</div>
            </div>
            <div style={s.statCard('#dbeafe')}>
              <div style={s.statValue}>{sim.p95_bankroll_change != null ? `+${sim.p95_bankroll_change?.toFixed(1)}u` : '—'}</div>
              <div style={s.statLabel}>P95 Profit (upside)</div>
            </div>
          </div>

          {/* Fan chart */}
          <div style={s.card}>
            <div style={s.title}>Cumulative P&L Fan Chart (P5 / P50 / P95)</div>
            <ResponsiveContainer width="100%" height={280}>
              <AreaChart data={fanData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="bet" label={{ value: 'Bet #', position: 'insideBottom', offset: -5 }} />
                <YAxis label={{ value: 'Units', angle: -90, position: 'insideLeft' }} />
                <Tooltip formatter={v => `${v}u`} />
                <Area type="monotone" dataKey="p95" stroke="#10b981" fill="#d1fae5" fillOpacity={0.3} name="P95" dot={false} />
                <Area type="monotone" dataKey="p50" stroke="#6366f1" fill="#e0e7ff" fillOpacity={0.5} name="P50 (median)" dot={false} />
                <Area type="monotone" dataKey="p5"  stroke="#ef4444" fill="#fee2e2" fillOpacity={0.3} name="P5 (downside)" dot={false} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </>
      )}

      {/* Link to full projector */}
      <div style={s.card}>
        <div style={s.title}>Multi-Season Projection</div>
        <p style={{ fontSize: 13, color: '#6b7280', marginBottom: 12 }}>
          See your bankroll growth trajectory over 3 seasons with P10/P50/P90 paths.
        </p>
        <Link style={s.link} to="/bankroll">Open Bankroll Projector →</Link>
      </div>
    </div>
  );
}
