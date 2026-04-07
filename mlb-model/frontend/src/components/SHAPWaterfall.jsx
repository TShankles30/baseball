import React from 'react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ReferenceLine, Cell, ResponsiveContainer, LabelList,
} from 'recharts'

const styles = {
  container: {
    width: '100%',
  },
  header: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: '8px',
    fontSize: '13px',
    color: '#94a3b8',
  },
  prob: {
    fontWeight: '700',
    fontSize: '15px',
    color: '#38bdf8',
  },
  legend: {
    display: 'flex',
    gap: '16px',
    fontSize: '12px',
    color: '#94a3b8',
    marginTop: '8px',
  },
  legendItem: {
    display: 'flex',
    alignItems: 'center',
    gap: '4px',
  },
  legendDot: {
    width: '10px',
    height: '10px',
    borderRadius: '2px',
  },
}

const CustomTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null
  const d = payload[0]?.payload
  return (
    <div style={{
      background: '#1e293b',
      border: '1px solid #334155',
      borderRadius: '8px',
      padding: '10px 14px',
      fontSize: '13px',
    }}>
      <div style={{ fontWeight: '600', color: '#e2e8f0', marginBottom: '4px' }}>
        {d.human_label || d.feature}
      </div>
      <div style={{ color: d.value >= 0 ? '#22c55e' : '#ef4444' }}>
        SHAP: {d.value >= 0 ? '+' : ''}{(d.value * 100).toFixed(1)}%
      </div>
      {d.feature_value !== undefined && (
        <div style={{ color: '#94a3b8', marginTop: '2px' }}>
          Value: {typeof d.feature_value === 'number' ? d.feature_value.toFixed(3) : d.feature_value}
        </div>
      )}
    </div>
  )
}

export default function SHAPWaterfall({ shapValues = [], baseProbability = 0.5, finalProbability }) {
  const topN = shapValues.slice(0, 12)
  const data = topN.map(f => ({
    feature: f.feature,
    human_label: f.human_label || f.feature,
    value: f.shap_value,
    feature_value: f.feature_value,
  }))

  const finalProb = finalProbability ?? (baseProbability + topN.reduce((s, f) => s + (f.shap_value || 0), 0))

  return (
    <div style={styles.container}>
      <div style={styles.header}>
        <span>Base probability: <strong>{(baseProbability * 100).toFixed(1)}%</strong></span>
        <span style={styles.prob}>Final: {(finalProb * 100).toFixed(1)}%</span>
      </div>
      <ResponsiveContainer width="100%" height={320}>
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 4, right: 60, left: 120, bottom: 4 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#334155" horizontal={false} />
          <XAxis
            type="number"
            tickFormatter={v => `${(v * 100).toFixed(0)}%`}
            tick={{ fill: '#94a3b8', fontSize: 11 }}
            axisLine={{ stroke: '#334155' }}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="human_label"
            tick={{ fill: '#cbd5e1', fontSize: 11 }}
            axisLine={false}
            tickLine={false}
            width={115}
          />
          <Tooltip content={<CustomTooltip />} />
          <ReferenceLine x={0} stroke="#475569" strokeWidth={2} />
          <Bar dataKey="value" radius={[0, 3, 3, 0]} maxBarSize={22}>
            {data.map((entry, index) => (
              <Cell
                key={`cell-${index}`}
                fill={entry.value >= 0 ? '#22c55e' : '#ef4444'}
                fillOpacity={0.85}
              />
            ))}
            <LabelList
              dataKey="value"
              position="right"
              formatter={v => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`}
              style={{ fill: '#94a3b8', fontSize: 10 }}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div style={styles.legend}>
        <div style={styles.legendItem}>
          <div style={{ ...styles.legendDot, background: '#22c55e' }} />
          <span>Favors home / over</span>
        </div>
        <div style={styles.legendItem}>
          <div style={{ ...styles.legendDot, background: '#ef4444' }} />
          <span>Favors away / under</span>
        </div>
      </div>
    </div>
  )
}
