import React from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Cell,
} from 'recharts';

const COLORS = [
  '#22c55e', '#16a34a', '#4ade80', '#86efac',
  '#3b82f6', '#2563eb', '#60a5fa', '#93c5fd',
  '#f59e0b', '#d97706', '#fbbf24', '#fde68a',
];

export default function FeatureImportanceBar({ features }) {
  if (!features || features.length === 0) {
    return <div className="empty-state">No feature importance data. Train XGBoost model first.</div>;
  }

  // Take top 15
  const top = [...features]
    .sort((a, b) => b.importance - a.importance)
    .slice(0, 15)
    .reverse(); // reverse so highest is at top in horizontal bar

  const maxImp = Math.max(...top.map(f => f.importance));

  return (
    <div className="chart-container">
      <h3 className="chart-title">Feature Importance (XGBoost)</h3>
      <ResponsiveContainer width="100%" height={Math.max(300, top.length * 22)}>
        <BarChart
          data={top}
          layout="vertical"
          margin={{ top: 5, right: 30, left: 160, bottom: 5 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#334155" horizontal={false} />
          <XAxis
            type="number"
            domain={[0, maxImp * 1.1]}
            tick={{ fill: '#94a3b8', fontSize: 11 }}
            tickFormatter={v => v.toFixed(3)}
          />
          <YAxis
            type="category"
            dataKey="feature"
            tick={{ fill: '#cbd5e1', fontSize: 12 }}
            width={155}
          />
          <Tooltip
            formatter={(v) => [v.toFixed(4), 'Importance']}
            contentStyle={{ background: '#1e293b', border: '1px solid #334155' }}
            labelStyle={{ color: '#e2e8f0' }}
          />
          <Bar dataKey="importance" radius={[0, 4, 4, 0]}>
            {top.map((_, i) => (
              <Cell key={i} fill={COLORS[i % COLORS.length]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
