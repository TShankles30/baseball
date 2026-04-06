import React, { useEffect, useState } from 'react';
import { api } from '../api/client';
import FeatureImportanceBar from '../components/FeatureImportanceBar';
import CLVChart from '../components/CLVChart';
import StatCard from '../components/StatCard';
import {
  ScatterChart, Scatter, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ReferenceLine, Cell,
  BarChart, Bar,
} from 'recharts';

// Calibration chart: bucket predicted probs into deciles, compare to actual win%
function CalibrationChart({ bets }) {
  if (!bets || bets.length === 0) return null;

  const settled = bets.filter(b => b.result !== 'PENDING' && b.model_prob != null);
  if (settled.length < 20) {
    return <div className="empty-state">Need at least 20 settled bets for calibration chart.</div>;
  }

  const buckets = Array.from({ length: 10 }, (_, i) => ({
    range: `${i * 10}–${(i + 1) * 10}%`,
    mid:   (i + 0.5) / 10,
    predicted: 0, actual: 0, count: 0,
  }));

  settled.forEach(b => {
    const idx = Math.min(Math.floor(b.model_prob * 10), 9);
    buckets[idx].predicted += b.model_prob;
    buckets[idx].actual    += b.result === 'WIN' ? 1 : 0;
    buckets[idx].count++;
  });

  const data = buckets
    .filter(bk => bk.count > 0)
    .map(bk => ({
      range:     bk.range,
      predicted: parseFloat((bk.predicted / bk.count * 100).toFixed(1)),
      actual:    parseFloat((bk.actual    / bk.count * 100).toFixed(1)),
      count:     bk.count,
    }));

  return (
    <div className="chart-container">
      <h3 className="chart-title">Model Calibration (Predicted vs Actual Win%)</h3>
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={data} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
          <XAxis dataKey="range" tick={{ fill: '#94a3b8', fontSize: 10 }} />
          <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} unit="%" domain={[0, 100]} />
          <Tooltip
            contentStyle={{ background: '#1e293b', border: '1px solid #334155' }}
            formatter={(v, n) => [`${v}%`, n]}
          />
          <Bar dataKey="predicted" name="Predicted" fill="#3b82f6" radius={[3, 3, 0, 0]} />
          <Bar dataKey="actual"    name="Actual"    fill="#22c55e" radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
      <p className="chart-note">Blue = model predicted win% · Green = actual win% per probability bucket</p>
    </div>
  );
}

export default function ModelInsights() {
  const [features,  setFeatures]  = useState([]);
  const [clvData,   setClvData]   = useState({});
  const [validity,  setValidity]  = useState(null);
  const [bets,      setBets]      = useState([]);
  const [loading,   setLoading]   = useState(true);
  const [error,     setError]     = useState('');

  useEffect(() => {
    const load = async () => {
      setLoading(true);
      setError('');
      try {
        const [featRes, clvRes, betsRes] = await Promise.all([
          api.getFeatureImportance(),
          api.getCLV(),
          api.getBets({}),
        ]);
        setFeatures(featRes.data.features  || []);
        setClvData(clvRes.data.report     || {});
        setValidity(clvRes.data.validity  || null);
        setBets(betsRes.data.bets         || []);
      } catch {
        setError('Could not load model data.');
      } finally {
        setLoading(false);
      }
    };
    load();
  }, []);

  if (loading) return <div className="loading">Loading model insights...</div>;

  return (
    <div className="page">
      <h1 className="page-title">Model Insights</h1>

      {error && <div className="error-banner">{error}</div>}

      {/* Model Validity */}
      {validity && (
        <div className={`validity-banner ${validity.is_valid ? 'valid' : 'invalid'}`}>
          <div className="validity-icon">{validity.is_valid ? '✓' : '○'}</div>
          <div className="validity-body">
            <strong>{validity.is_valid ? 'Model Validity Confirmed' : 'Model Validity Unconfirmed'}</strong>
            <span>{validity.reason}</span>
            {validity.n_bets != null && (
              <span className="validity-stats">
                {validity.n_bets} bets · Avg CLV: {validity.avg_clv != null
                  ? (validity.avg_clv > 0 ? '+' : '') + (validity.avg_clv * 100).toFixed(2) + '%'
                  : '--'}
                {validity.z_score != null ? ` · z=${validity.z_score}` : ''}
              </span>
            )}
          </div>
        </div>
      )}

      {/* CLV Summary */}
      {clvData.n_bets > 0 && (
        <div className="stat-grid stat-grid-3">
          <StatCard label="Avg CLV"    value={`${(clvData.avg_clv > 0 ? '+' : '')}${(clvData.avg_clv * 100)?.toFixed(2)}%`} positive={clvData.avg_clv > 0} negative={clvData.avg_clv < 0} />
          <StatCard label="Median CLV" value={`${(clvData.median_clv > 0 ? '+' : '')}${(clvData.median_clv * 100)?.toFixed(2)}%`} />
          <StatCard label="+CLV Rate"  value={`${clvData.positive_clv_pct?.toFixed(1)}%`} positive={clvData.positive_clv_pct > 50} />
        </div>
      )}

      {/* Feature Importance */}
      <div className="section">
        <FeatureImportanceBar features={features} />
      </div>

      {/* Calibration */}
      <div className="section">
        <CalibrationChart bets={bets} />
      </div>

      {/* CLV Distribution */}
      <div className="section">
        <CLVChart bets={bets} />
      </div>

      {/* CLV-Win correlation note */}
      {clvData.clv_win_correlation != null && (
        <div className="insight-card">
          <h3>CLV → Outcome Correlation</h3>
          <p>
            Correlation between CLV and win outcome: <strong>{clvData.clv_win_correlation.toFixed(3)}</strong>.
            {clvData.clv_win_correlation > 0.1
              ? ' Positive CLV is predictive of wins — the model is adding real value.'
              : ' Correlation is low. More bets needed to establish signal.'}
          </p>
        </div>
      )}
    </div>
  );
}
