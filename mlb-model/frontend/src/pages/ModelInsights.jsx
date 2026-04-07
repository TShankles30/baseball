import { useState, useEffect } from 'react';
import axios from 'axios';
import FeatureGroupChart from '../components/FeatureGroupChart';
import { LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer, ReferenceLine } from 'recharts';

export default function ModelInsights() {
  const [attribution, setAttribution] = useState(null);
  const [history, setHistory] = useState([]);
  const [health, setHealth] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      axios.get('/api/model/group-attribution').catch(() => ({ data: null })),
      axios.get('/api/model/group-attribution/history').catch(() => ({ data: { history: [] } })),
      axios.get('/api/model/health').catch(() => ({ data: { model_health: [] } })),
    ]).then(([attrResp, histResp, healthResp]) => {
      setAttribution(attrResp.data?.group_attribution);
      setHistory(histResp.data?.history || []);
      setHealth(healthResp.data?.model_health || []);
      setLoading(false);
    });
  }, []);

  const s = {
    container: { maxWidth: 900, margin: '0 auto', padding: '20px 16px' },
    section: { background: '#fff', border: '1px solid #e5e7eb', borderRadius: 8, padding: 24, marginBottom: 16 },
    title: { fontSize: 18, fontWeight: 700, marginBottom: 16, color: '#1e293b' },
    healthRow: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '10px 0', borderBottom: '1px solid #f3f4f6', fontSize: 14 },
    badge: (color) => ({ background: color, color: '#fff', padding: '2px 8px', borderRadius: 4, fontSize: 11, fontWeight: 700 }),
    infoBox: { background: '#f0f9ff', border: '1px solid #bae6fd', borderRadius: 8, padding: 16, fontSize: 13, color: '#0369a1', marginBottom: 16 },
    table: { width: '100%', borderCollapse: 'collapse', fontSize: 13 },
    th: { background: '#f8fafc', padding: '8px 12px', textAlign: 'left', borderBottom: '2px solid #e5e7eb', fontSize: 12 },
    td: { padding: '8px 12px', borderBottom: '1px solid #f3f4f6' },
  };

  if (loading) return <div style={s.container}>Loading model insights...</div>;

  const overfitData = health.map(h => ({
    version: h.version?.slice(-8),
    train_auc: h.train_auc,
    cv_auc: h.cv_auc,
    gap: h.overfit_gap,
  }));

  return (
    <div style={s.container}>
      <h2 style={{ marginBottom: 4 }}>Model Insights</h2>
      <p style={{ color: '#6b7280', fontSize: 14, marginBottom: 20 }}>
        SHAP group attribution, overfit monitoring, and feature health.
      </p>

      <div style={s.infoBox}>
        <strong>How to read group attribution:</strong> If "market" features are near 0%, your model isn't learning
        from line movement — investigate. If "pitching" consistently dominates but "park_weather" is low,
        consider deeper weather/park feature engineering.
      </div>

      {/* Feature group attribution */}
      <div style={s.section}>
        <div style={s.title}>Feature Group Attribution (SHAP)</div>
        {attribution?.group_pct
          ? <FeatureGroupChart groupAttribution={attribution.group_pct} title="Current Attribution" />
          : <div style={{ color: '#9ca3af', fontSize: 13 }}>No attribution data yet. Run pipeline to generate SHAP values.</div>}
      </div>

      {/* Overfit monitor */}
      <div style={s.section}>
        <div style={s.title}>Overfit Monitor</div>
        {overfitData.length > 0 ? (
          <>
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={overfitData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="version" />
                <YAxis domain={[0.5, 1.0]} />
                <Tooltip />
                <Line type="monotone" dataKey="train_auc" stroke="#6366f1" name="Train AUC" />
                <Line type="monotone" dataKey="cv_auc"    stroke="#10b981" name="CV AUC" />
                <ReferenceLine y={0.07} stroke="#ef4444" strokeDasharray="4 4" label="Gap limit" yAxisId={false} />
              </LineChart>
            </ResponsiveContainer>
            <div style={{ marginTop: 16 }}>
              <table style={s.table}>
                <thead><tr>
                  {['Model Type', 'Version', 'Train AUC', 'CV AUC', 'Gap', 'Date'].map(h => <th key={h} style={s.th}>{h}</th>)}
                </tr></thead>
                <tbody>
                  {health.slice(0, 10).map((h, i) => (
                    <tr key={i}>
                      <td style={s.td}>{h.model_type}</td>
                      <td style={s.td}>{h.version?.slice(-12)}</td>
                      <td style={s.td}>{h.train_auc?.toFixed(4)}</td>
                      <td style={s.td}>{h.cv_auc?.toFixed(4)}</td>
                      <td style={s.td}>
                        <span style={s.badge(h.overfit_gap > 0.07 ? '#ef4444' : '#10b981')}>
                          {h.overfit_gap?.toFixed(4)}
                        </span>
                      </td>
                      <td style={s.td}>{h.run_date?.split('T')[0]}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : <div style={{ color: '#9ca3af', fontSize: 13 }}>No model health records yet.</div>}
      </div>

      {/* Group attribution history */}
      {history.length > 0 && (
        <div style={s.section}>
          <div style={s.title}>Attribution Drift History</div>
          <p style={{ fontSize: 13, color: '#6b7280', marginBottom: 12 }}>
            If a top-2 group drops below top-5 across versions, that signal category may be getting priced in by markets.
          </p>
          <div style={{ overflowX: 'auto' }}>
            <table style={s.table}>
              <thead><tr>
                {['Version', 'Date', 'Group', 'SHAP %'].map(h => <th key={h} style={s.th}>{h}</th>)}
              </tr></thead>
              <tbody>
                {history.slice(0, 30).map((h, i) => (
                  <tr key={i}>
                    <td style={s.td}>{h.model_version?.slice(-8)}</td>
                    <td style={s.td}>{h.run_date?.split('T')[0]}</td>
                    <td style={s.td}>{h.group_name}</td>
                    <td style={s.td}>{h.shap_pct?.toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
