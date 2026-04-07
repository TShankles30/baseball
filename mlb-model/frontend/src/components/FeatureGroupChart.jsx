import React from 'react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  Cell, LabelList, ResponsiveContainer,
} from 'recharts'

const GROUP_COLORS = {
  pitching: '#3b82f6',
  offense: '#22c55e',
  bullpen: '#14b8a6',
  park_weather: '#f97316',
  umpire: '#a855f7',
  defense: '#f59e0b',
  baserunning: '#ec4899',
  lineup: '#06b6d4',
  other: '#64748b',
}

function getGroupColor(group) {
  const key = (group || '').toLowerCase()
  for (const [k, v] of Object.entries(GROUP_COLORS)) {
    if (key.includes(k)) return v
  }
  return GROUP_COLORS.other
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
      <div style={{ fontWeight: '600', color: '#e2e8f0', marginBottom: '4px' }}>{d.group}</div>
      <div style={{ color: '#38bdf8' }}>Contribution: {d.pct.toFixed(1)}%</div>
      {d.raw !== undefined && (
        <div style={{ color: '#94a3b8', marginTop: '2px' }}>
          Avg SHAP: {d.raw >= 0 ? '+' : ''}{(d.raw * 100).toFixed(2)}%
        </div>
      )}
    </div>
  )
}

export default function FeatureGroupChart({ groupAttribution = [], title = 'Feature Group Attribution' }) {
  const sorted = [...groupAttribution].sort((a, b) => b.pct - a.pct)

  const data = sorted.map(item => ({
    group: item.group || item.name || 'Other',
    pct: typeof item.pct === 'number' ? item.pct : (item.contribution || 0),
    raw: item.raw_shap,
  }))

  return (
    <div style={{ width: '100%' }}>
      {title && (
        <div style={{ fontSize: '13px', fontWeight: '600', color: '#cbd5e1', marginBottom: '10px' }}>
          {title}
        </div>
      )}
      {data.length === 0 ? (
        <div style={{ color: '#64748b', fontSize: '13px', textAlign: 'center', padding: '20px 0' }}>
          No attribution data
        </div>
      ) : (
        <ResponsiveContainer width="100%" height={Math.max(160, data.length * 32)}>
          <BarChart
            data={data}
            layout="vertical"
            margin={{ top: 4, right: 56, left: 90, bottom: 4 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" horizontal={false} />
            <XAxis
              type="number"
              tickFormatter={v => `${v.toFixed(0)}%`}
              tick={{ fill: '#94a3b8', fontSize: 11 }}
              axisLine={{ stroke: '#334155' }}
              tickLine={false}
            />
            <YAxis
              type="category"
              dataKey="group"
              tick={{ fill: '#cbd5e1', fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              width={85}
            />
            <Tooltip content={<CustomTooltip />} />
            <Bar dataKey="pct" radius={[0, 4, 4, 0]} maxBarSize={20}>
              {data.map((entry, idx) => (
                <Cell key={idx} fill={getGroupColor(entry.group)} fillOpacity={0.85} />
              ))}
              <LabelList
                dataKey="pct"
                position="right"
                formatter={v => `${v.toFixed(1)}%`}
                style={{ fill: '#94a3b8', fontSize: 10 }}
              />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      )}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginTop: '8px' }}>
        {data.map((entry, idx) => (
          <div key={idx} style={{ display: 'flex', alignItems: 'center', gap: '4px', fontSize: '11px', color: '#94a3b8' }}>
            <div style={{ width: '8px', height: '8px', borderRadius: '2px', background: getGroupColor(entry.group), flexShrink: 0 }} />
            {entry.group}
          </div>
        ))}
      </div>
    </div>
  )
}
