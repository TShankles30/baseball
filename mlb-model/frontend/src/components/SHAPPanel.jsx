import React, { useState, useEffect } from 'react'
import axios from 'axios'
import SHAPWaterfall from './SHAPWaterfall.jsx'
import FeatureGroupChart from './FeatureGroupChart.jsx'
import DataFreshnessBar from './DataFreshnessBar.jsx'

const styles = {
  container: {
    marginTop: '12px',
    background: '#0f172a',
    border: '1px solid #334155',
    borderRadius: '8px',
    padding: '16px',
  },
  warning: {
    background: '#422006',
    border: '1px solid #d97706',
    borderRadius: '6px',
    padding: '8px 12px',
    color: '#fcd34d',
    fontSize: '12px',
    marginBottom: '12px',
    display: 'flex',
    alignItems: 'center',
    gap: '6px',
  },
  section: {
    marginBottom: '20px',
  },
  sectionTitle: {
    fontSize: '12px',
    fontWeight: '600',
    color: '#94a3b8',
    textTransform: 'uppercase',
    letterSpacing: '0.05em',
    marginBottom: '10px',
  },
  divider: {
    borderTop: '1px solid #1e293b',
    margin: '16px 0',
  },
}

export default function SHAPPanel({ gameId, isExpanded }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (!isExpanded || !gameId) return
    setLoading(true)
    setError(null)
    axios.get(`/api/game/${gameId}/explain`)
      .then(res => {
        setData(res.data)
        setLoading(false)
      })
      .catch(() => {
        setError(true)
        setLoading(false)
      })
  }, [isExpanded, gameId])

  if (!isExpanded) return null

  if (loading) {
    return (
      <div style={styles.container}>
        <div style={{ color: '#94a3b8', fontSize: '13px' }}>Loading explanation...</div>
      </div>
    )
  }

  if (error) {
    return (
      <div style={styles.container}>
        <div style={{ color: '#ef4444', fontSize: '13px' }}>Error loading data</div>
      </div>
    )
  }

  if (!data) return null

  const isStale = data.data_quality?.stale === true || data.data_quality?.warning

  return (
    <div style={styles.container}>
      {isStale && (
        <div style={styles.warning}>
          <span>⚠</span>
          <span>
            {data.data_quality?.message || 'Some input data is stale — prediction confidence may be reduced.'}
          </span>
        </div>
      )}

      <div style={styles.section}>
        <div style={styles.sectionTitle}>Feature Contributions (SHAP)</div>
        <SHAPWaterfall
          shapValues={data.shap_values || []}
          baseProbability={data.base_probability || 0.5}
          finalProbability={data.final_probability}
        />
      </div>

      {data.group_attribution && data.group_attribution.length > 0 && (
        <>
          <div style={styles.divider} />
          <div style={styles.section}>
            <FeatureGroupChart
              groupAttribution={data.group_attribution}
              title="Group Attribution"
            />
          </div>
        </>
      )}

      {data.data_as_of && (
        <>
          <div style={styles.divider} />
          <div style={styles.section}>
            <div style={styles.sectionTitle}>Data Freshness</div>
            <DataFreshnessBar dataAsOf={data.data_as_of} />
          </div>
        </>
      )}
    </div>
  )
}
