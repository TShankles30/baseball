import { useState, useEffect } from 'react';
import axios from 'axios';
import { LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer, ReferenceLine } from 'recharts';

export default function BankrollProjector() {
  const [form, setForm] = useState({ starting_bankroll: 3000, win_rate: 54, avg_edge: 3 });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [desiredBet, setDesiredBet] = useState(30);

  useEffect(() => {
    axios.get('/api/bankroll/projection').then(r => setResult(r.data)).catch(() => {});
  }, []);

  const runProjection = () => {
    setLoading(true);
    axios.post('/api/bankroll/projection/run', {
      starting_bankroll: Number(form.starting_bankroll),
      win_rate: Number(form.win_rate) / 100,
      avg_edge: Number(form.avg_edge) / 100,
    }).then(r => { setResult(r.data); setLoading(false); }).catch(() => setLoading(false));
  };

  const chartData = result ? result.weeks?.map((w, i) => ({
    week: w, p10: result.p10?.[i], p50: result.p50?.[i], p90: result.p90?.[i]
  })) : [];

  const s = {
    container: { maxWidth: 900, margin: '0 auto', padding: '20px 16px' },
    card: { background: '#fff', border: '1px solid #e5e7eb', borderRadius: 8, padding: 24, marginBottom: 16 },
    title: { fontSize: 18, fontWeight: 700, marginBottom: 16, color: '#1e293b' },
    formRow: { display: 'flex', gap: 16, marginBottom: 16, flexWrap: 'wrap', alignItems: 'flex-end' },
    label: { fontSize: 13, color: '#374151', marginBottom: 4, display: 'block' },
    input: { padding: '8px 12px', border: '1px solid #d1d5db', borderRadius: 6, fontSize: 15, width: 140 },
    btn: { background: '#6366f1', color: '#fff', border: 'none', padding: '10px 24px', borderRadius: 6, cursor: 'pointer', fontSize: 15, fontWeight: 600 },
    statsGrid: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 12, marginBottom: 16 },
    statCard: (color) => ({ background: color, borderRadius: 8, padding: '16px 20px' }),
    statValue: { fontSize: 24, fontWeight: 800, marginBottom: 4 },
    statLabel: { fontSize: 12, opacity: 0.8 },
    callouts: { display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12, marginBottom: 16 },
    callout: (bg) => ({ background: bg, borderRadius: 8, padding: '14px 16px', textAlign: 'center' }),
    calloutTitle: { fontSize: 13, fontWeight: 700, marginBottom: 4 },
    calloutVal: { fontSize: 18, fontWeight: 800 },
    interpretation: { background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: 8, padding: 16, fontSize: 14, color: '#475569', lineHeight: 1.6 },
  };

  const xAxisTick = (v) => {
    if (v === 0) return 'Start';
    if (v === 26) return 'Season 1';
    if (v === 52) return 'Season 2';
    if (v === 78) return 'Season 3';
    return '';
  };

  return (
    <div style={s.container}>
      <h2 style={{ marginBottom: 4 }}>Bankroll Projector</h2>
      <p style={{ color: '#6b7280', fontSize: 14, marginBottom: 20 }}>
        Monte Carlo simulation of bankroll trajectories over 3 seasons (78 weeks).
        P10/P50/P90 percentile paths.
      </p>

      {/* Input form */}
      <div style={s.card}>
        <div style={s.title}>Run Projection</div>
        <div style={s.formRow}>
          <div>
            <label style={s.label}>Starting Bankroll ($)</label>
            <input style={s.input} type="number" value={form.starting_bankroll}
              onChange={e => setForm(f => ({...f, starting_bankroll: e.target.value}))} />
          </div>
          <div>
            <label style={s.label}>Win Rate (%)</label>
            <input style={s.input} type="number" min="40" max="70" value={form.win_rate}
              onChange={e => setForm(f => ({...f, win_rate: e.target.value}))} />
          </div>
          <div>
            <label style={s.label}>Avg Edge (%)</label>
            <input style={s.input} type="number" min="1" max="15" value={form.avg_edge}
              onChange={e => setForm(f => ({...f, avg_edge: e.target.value}))} />
          </div>
          <button style={s.btn} onClick={runProjection} disabled={loading}>
            {loading ? 'Running...' : 'Run Projection'}
          </button>
        </div>
      </div>

      {/* Min viable callouts */}
      <div style={s.callouts}>
        <div style={s.callout('#fef3c7')}>
          <div style={s.calloutTitle}>Minimum Viable</div>
          <div style={s.calloutVal}>$1,500</div>
          <div style={{ fontSize: 12, color: '#92400e', marginTop: 4 }}>Offshore minimum bets at $10-20/bet</div>
        </div>
        <div style={s.callout('#d1fae5')}>
          <div style={s.calloutTitle}>Comfortable</div>
          <div style={s.calloutVal}>$3,000–5,000</div>
          <div style={{ fontSize: 12, color: '#065f46', marginTop: 4 }}>Meaningful bets, line shopping viable</div>
        </div>
        <div style={s.callout('#dbeafe')}>
          <div style={s.calloutTitle}>Optimal</div>
          <div style={s.calloutVal}>$10,000+</div>
          <div style={{ fontSize: 12, color: '#1e40af', marginTop: 4 }}>Reach max limits, best CLV opportunities</div>
        </div>
      </div>

      {result && (
        <>
          {/* Key stats */}
          <div style={s.statsGrid}>
            <div style={s.statCard('#e0f2fe')}>
              <div style={s.statValue}>${result.p50_final?.toLocaleString()}</div>
              <div style={s.statLabel}>Median Final (P50)</div>
            </div>
            <div style={s.statCard('#dcfce7')}>
              <div style={s.statValue}>${result.p90_final?.toLocaleString()}</div>
              <div style={s.statLabel}>Best Case (P90)</div>
            </div>
            <div style={s.statCard('#fee2e2')}>
              <div style={s.statValue}>${result.p10_final?.toLocaleString()}</div>
              <div style={s.statLabel}>Worst Case (P10)</div>
            </div>
            <div style={s.statCard('#fef3c7')}>
              <div style={s.statValue}>{result.prob_double ? (result.prob_double * 100).toFixed(0) : '—'}%</div>
              <div style={s.statLabel}>Prob of Doubling</div>
            </div>
            <div style={s.statCard('#f3e8ff')}>
              <div style={s.statValue}>{result.prob_ruin ? (result.prob_ruin * 100).toFixed(0) : '—'}%</div>
              <div style={s.statLabel}>Prob of Ruin (−50%)</div>
            </div>
            <div style={s.statCard('#f0fdf4')}>
              <div style={s.statValue}>${result.expected_unit_size_12mo?.toLocaleString()}</div>
              <div style={s.statLabel}>Unit Size at 12 Months (P50)</div>
            </div>
          </div>

          {/* Chart */}
          {chartData.length > 0 && (
            <div style={s.card}>
              <div style={s.title}>Bankroll Trajectory (P10/P50/P90)</div>
              <ResponsiveContainer width="100%" height={320}>
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="week" tickFormatter={xAxisTick} />
                  <YAxis tickFormatter={v => `$${(v/1000).toFixed(0)}k`} />
                  <Tooltip formatter={(v) => `$${v?.toLocaleString()}`} />
                  <Line type="monotone" dataKey="p90" stroke="#10b981" strokeWidth={2} dot={false} name="P90 (best)" />
                  <Line type="monotone" dataKey="p50" stroke="#6366f1" strokeWidth={3} dot={false} name="P50 (median)" />
                  <Line type="monotone" dataKey="p10" stroke="#ef4444" strokeWidth={2} dot={false} name="P10 (worst)" />
                  <ReferenceLine y={Number(form.starting_bankroll)} stroke="#9ca3af" strokeDasharray="4 4" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}

          {/* Interpretation */}
          {result.interpretation && (
            <div style={s.interpretation}>{result.interpretation}</div>
          )}
        </>
      )}

      {/* Recommended bankroll calculator */}
      <div style={s.card}>
        <div style={s.title}>Recommended Bankroll Calculator</div>
        <p style={{ fontSize: 13, color: '#6b7280', marginBottom: 12 }}>
          Given your desired bet size in dollars, calculate the starting bankroll needed (1 unit = 1% of bankroll).
        </p>
        <div style={s.formRow}>
          <div>
            <label style={s.label}>Desired bet size ($)</label>
            <input style={s.input} type="number" value={desiredBet}
              onChange={e => setDesiredBet(e.target.value)} />
          </div>
          <div style={{ paddingBottom: 4 }}>
            <span style={{ fontSize: 15, color: '#374151' }}>→ Recommended bankroll: </span>
            <strong style={{ fontSize: 18, color: '#6366f1' }}>${(Number(desiredBet) * 100).toLocaleString()}</strong>
          </div>
        </div>
      </div>
    </div>
  );
}
