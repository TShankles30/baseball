import React from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ReferenceLine, Cell,
} from 'recharts';

function buildHistogram(clvValues, bins = 12) {
  if (!clvValues || clvValues.length === 0) return [];
  const vals  = clvValues.map(v => v * 100); // convert to pct
  const min   = Math.min(...vals);
  const max   = Math.max(...vals);
  const width = (max - min) / bins || 1;

  const buckets = Array.from({ length: bins }, (_, i) => ({
    label: `${(min + i * width).toFixed(1)}%`,
    count: 0,
    mid:   min + (i + 0.5) * width,
  }));

  vals.forEach(v => {
    const idx = Math.min(Math.floor((v - min) / width), bins - 1);
    buckets[idx].count++;
  });

  return buckets;
}

export default function CLVChart({ bets }) {
  const clvData = (bets || [])
    .filter(b => b.clv != null && b.result !== 'PENDING')
    .map(b => b.clv);

  if (clvData.length === 0) {
    return <div className="empty-state chart-empty">No CLV data yet. Settle bets with closing odds to see CLV distribution.</div>;
  }

  const hist = buildHistogram(clvData);
  const avg  = clvData.reduce((a, b) => a + b, 0) / clvData.length;

  return (
    <div className="chart-container">
      <div className="chart-header-row">
        <h3 className="chart-title">CLV Distribution</h3>
        <span className={`avg-clv-badge ${avg > 0 ? 'positive' : 'negative'}`}>
          Avg CLV: {avg > 0 ? '+' : ''}{(avg * 100).toFixed(2)}%
        </span>
      </div>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={hist} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
          <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 10 }} />
          <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
          <Tooltip
            formatter={(v) => [v, 'Bets']}
            contentStyle={{ background: '#1e293b', border: '1px solid #334155' }}
            labelStyle={{ color: '#94a3b8' }}
          />
          <ReferenceLine x="0.0%" stroke="#22c55e" strokeDasharray="4 4" />
          <Bar dataKey="count" radius={[3, 3, 0, 0]}>
            {hist.map((entry, i) => (
              <Cell key={i} fill={entry.mid >= 0 ? '#22c55e' : '#ef4444'} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
