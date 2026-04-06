import React from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ReferenceLine,
} from 'recharts';

export default function ROIChart({ data }) {
  if (!data || data.length === 0) {
    return <div className="empty-state chart-empty">No performance data yet.</div>;
  }

  // Build cumulative profit series
  let cumProfit = 0;
  const chartData = data.map(d => {
    cumProfit += d.profit ?? 0;
    return {
      month: d.month,
      roi:   d.roi_pct,
      cumProfit: parseFloat(cumProfit.toFixed(2)),
      bets:  d.bets,
    };
  });

  const CustomTooltip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null;
    return (
      <div className="chart-tooltip">
        <p className="tooltip-label">{label}</p>
        {payload.map(p => (
          <p key={p.name} style={{ color: p.color }}>
            {p.name}: {p.value > 0 ? '+' : ''}{p.value}{p.name === 'roi' ? '%' : ' u'}
          </p>
        ))}
      </div>
    );
  };

  return (
    <div className="chart-container">
      <h3 className="chart-title">Cumulative P&L (units)</h3>
      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={chartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
          <XAxis dataKey="month" tick={{ fill: '#94a3b8', fontSize: 11 }} />
          <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
          <Tooltip content={<CustomTooltip />} />
          <ReferenceLine y={0} stroke="#475569" strokeDasharray="4 4" />
          <Line
            type="monotone"
            dataKey="cumProfit"
            name="Profit"
            stroke="#22c55e"
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 5 }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
