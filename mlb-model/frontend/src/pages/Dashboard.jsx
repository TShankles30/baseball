import React, { useEffect, useState } from 'react';
import { TrendingUp, Target, DollarSign, Activity, CheckCircle, AlertCircle } from 'lucide-react';
import { api } from '../api/client';
import StatCard from '../components/StatCard';
import ROIChart from '../components/ROIChart';
import BetTable from '../components/BetTable';

export default function Dashboard() {
  const [summary,    setSummary]    = useState(null);
  const [monthly,    setMonthly]    = useState([]);
  const [recentBets, setRecentBets] = useState([]);
  const [openBets,   setOpenBets]   = useState([]);
  const [loading,    setLoading]    = useState(true);
  const [error,      setError]      = useState('');

  const load = async () => {
    setLoading(true);
    setError('');
    try {
      const [sumRes, monthRes, allRes] = await Promise.all([
        api.getSummary(),
        api.getStatsByMonth(),
        api.getBets({}),
      ]);
      setSummary(sumRes.data);
      setMonthly(monthRes.data.by_month || []);
      const bets = allRes.data.bets || [];
      setOpenBets(bets.filter(b => b.result === 'PENDING'));
      setRecentBets(bets.filter(b => b.result !== 'PENDING').slice(0, 10));
    } catch (err) {
      setError('Could not load data. Is the API server running?');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { load(); }, []);

  if (loading) return <div className="loading">Loading dashboard...</div>;
  if (error)   return <div className="error-banner">{error}</div>;

  const roi   = summary?.roi_pct ?? 0;
  const clv   = summary?.avg_clv ?? 0;
  const profit = summary?.total_profit ?? 0;

  return (
    <div className="page">
      <h1 className="page-title">Dashboard</h1>

      {/* Stat Cards */}
      <div className="stat-grid">
        <StatCard
          label="Total Bets"
          value={summary?.total_bets ?? 0}
          sub={`${summary?.settled_bets ?? 0} settled · ${summary?.pending_bets ?? 0} pending`}
          icon={Activity}
        />
        <StatCard
          label="Win Rate"
          value={`${summary?.win_rate_pct?.toFixed(1) ?? '--'}%`}
          sub={`${summary?.wins ?? 0}W – ${summary?.losses ?? 0}L – ${summary?.pushes ?? 0}P`}
          positive={summary?.win_rate_pct > 52}
          negative={summary?.win_rate_pct < 48}
          icon={Target}
        />
        <StatCard
          label="ROI"
          value={`${roi >= 0 ? '+' : ''}${roi.toFixed(2)}%`}
          sub={`${profit >= 0 ? '+' : ''}${profit.toFixed(2)} units profit`}
          positive={roi > 0}
          negative={roi < 0}
          icon={TrendingUp}
        />
        <StatCard
          label="Avg CLV"
          value={`${clv >= 0 ? '+' : ''}${(clv * 100).toFixed(2)}%`}
          sub={clv > 0 ? 'Beating the market' : 'Below market'}
          positive={clv > 0}
          negative={clv < 0}
          icon={DollarSign}
        />
      </div>

      {/* ROI Chart */}
      <div className="section">
        <ROIChart data={monthly} />
      </div>

      {/* Open Bets */}
      {openBets.length > 0 && (
        <div className="section">
          <h2 className="section-title">
            <AlertCircle size={16} className="text-yellow" />
            Open Bets ({openBets.length})
          </h2>
          <BetTable bets={openBets} showSettle={true} onRefresh={load} />
        </div>
      )}

      {/* Recent Settled */}
      <div className="section">
        <h2 className="section-title">
          <CheckCircle size={16} className="text-green" />
          Recent Results
        </h2>
        <BetTable bets={recentBets} showSettle={false} onRefresh={load} />
      </div>
    </div>
  );
}
