import { useState, useEffect } from 'react';
import axios from 'axios';
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';

function PoissonChart({ lambda }) {
  if (!lambda) return null;
  const data = Array.from({ length: 20 }, (_, k) => {
    const logP = k * Math.log(lambda) - lambda - Array.from({length:k}, (_, i) => Math.log(i+1)).reduce((a,b)=>a+b, 0);
    return { k, prob: Math.round(Math.exp(logP) * 1000) / 1000 };
  });
  return (
    <ResponsiveContainer width="100%" height={120}>
      <AreaChart data={data} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
        <XAxis dataKey="k" label={{ value: 'K', position: 'insideRight', offset: 0 }} />
        <YAxis tickFormatter={v => `${(v*100).toFixed(0)}%`} />
        <Tooltip formatter={v => `${(v*100).toFixed(1)}%`} />
        <Area type="monotone" dataKey="prob" fill="#c7d2fe" stroke="#6366f1" />
      </AreaChart>
    </ResponsiveContainer>
  );
}

export default function KProps() {
  const [kprops, setKprops] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    axios.get('/api/kprops/today')
      .then(r => { setKprops(r.data.kprops || []); setLoading(false); })
      .catch(() => setLoading(false));
  }, []);

  const s = {
    container: { maxWidth: 900, margin: '0 auto', padding: '20px 16px' },
    card: { background: '#fff', border: '1px solid #e5e7eb', borderRadius: 8, padding: 20, marginBottom: 16 },
    gameTitle: { fontSize: 16, fontWeight: 700, color: '#1e293b', marginBottom: 4 },
    lambda: { fontSize: 13, color: '#6b7280', marginBottom: 12 },
    betRow: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '8px 0', borderBottom: '1px solid #f3f4f6' },
    edge: (e) => ({ fontWeight: 700, fontSize: 15, color: e > 0.05 ? '#10b981' : e > 0.03 ? '#6366f1' : '#f59e0b' }),
    units: { fontSize: 13, color: '#6b7280' },
    betType: { fontSize: 12, background: '#e0e7ff', color: '#4338ca', padding: '2px 8px', borderRadius: 4 },
    empty: { textAlign: 'center', padding: 60, color: '#9ca3af' },
  };

  if (loading) return <div style={s.container}>Loading K props...</div>;

  return (
    <div style={s.container}>
      <h2 style={{ marginBottom: 4 }}>Strikeout Props</h2>
      <p style={{ color: '#6b7280', fontSize: 14, marginBottom: 20 }}>
        Value bets on pitcher strikeout totals. Requires min edge of 4% and 30+ IP sample.
      </p>

      {kprops.length === 0
        ? <div style={s.empty}>No K prop value bets found for today's games.</div>
        : kprops.map((game, i) => (
          <div key={i} style={s.card}>
            <div style={s.gameTitle}>{game.game_id}</div>
            <div style={s.lambda}>Combined K lambda: {game.combined_lambda} | Expected strikeouts: {game.combined_lambda}</div>
            <PoissonChart lambda={game.combined_lambda} />
            <div style={{ marginTop: 12 }}>
              {game.value_bets?.length > 0
                ? game.value_bets.map((bet, j) => (
                    <div key={j} style={s.betRow}>
                      <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
                        <span style={s.betType}>{bet.bet_type?.toUpperCase()}</span>
                        <span>Line: <strong>{bet.k_line}</strong></span>
                        <span style={{ fontSize: 13, color: '#6b7280' }}>{bet.book}</span>
                      </div>
                      <div style={{ display: 'flex', gap: 16, alignItems: 'center' }}>
                        <span style={{ fontSize: 13 }}>
                          {bet.odds > 0 ? `+${bet.odds}` : bet.odds}
                        </span>
                        <span style={s.edge(bet.edge)}>{(bet.edge * 100).toFixed(1)}% edge</span>
                      </div>
                    </div>
                  ))
                : <div style={{ color: '#9ca3af', fontSize: 13 }}>No value bets for this game.</div>}
            </div>
          </div>
        ))}
    </div>
  );
}
