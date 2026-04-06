import React, { useEffect, useState } from 'react';
import { Filter } from 'lucide-react';
import { api } from '../api/client';
import BetTable from '../components/BetTable';
import CLVChart from '../components/CLVChart';
import StatCard from '../components/StatCard';

const BET_TYPES   = ['', 'ML_HOME', 'ML_AWAY', 'OVER', 'UNDER', 'F5_OVER', 'F5_UNDER', 'RL_HOME', 'RL_AWAY'];
const BET_RESULTS = ['', 'PENDING', 'WIN', 'LOSS', 'PUSH'];

export default function BetTracker() {
  const [bets,      setBets]      = useState([]);
  const [byType,    setByType]    = useState([]);
  const [loading,   setLoading]   = useState(true);
  const [error,     setError]     = useState('');

  // Filters
  const [filterType,   setFilterType]   = useState('');
  const [filterResult, setFilterResult] = useState('');
  const [filterStart,  setFilterStart]  = useState('');
  const [filterEnd,    setFilterEnd]    = useState('');

  const load = async () => {
    setLoading(true);
    setError('');
    try {
      const [betsRes, typeRes] = await Promise.all([
        api.getBets({
          bet_type:   filterType   || undefined,
          status:     filterResult || undefined,
          start_date: filterStart  || undefined,
          end_date:   filterEnd    || undefined,
        }),
        api.getStatsByType(),
      ]);
      setBets(betsRes.data.bets || []);
      setByType(typeRes.data.by_type || []);
    } catch {
      setError('Could not load bets.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { load(); }, []);

  const handleFilter = (e) => {
    e.preventDefault();
    load();
  };

  const settled = bets.filter(b => b.result !== 'PENDING');
  const totalProfit = settled.reduce((s, b) => s + (b.profit_units ?? 0), 0);
  const winRate = settled.length ? (settled.filter(b => b.result === 'WIN').length / settled.length * 100) : 0;

  return (
    <div className="page">
      <h1 className="page-title">Bet Tracker</h1>

      {/* Quick stats */}
      <div className="stat-grid stat-grid-3">
        <StatCard label="Total Bets"  value={bets.length}  sub={`${settled.length} settled`} />
        <StatCard label="Win Rate"    value={`${winRate.toFixed(1)}%`} positive={winRate > 52} negative={winRate < 48} />
        <StatCard
          label="Net Profit"
          value={`${totalProfit >= 0 ? '+' : ''}${totalProfit.toFixed(2)} u`}
          positive={totalProfit > 0}
          negative={totalProfit < 0}
        />
      </div>

      {/* Filters */}
      <form className="filter-bar" onSubmit={handleFilter}>
        <Filter size={14} />
        <select value={filterType} onChange={e => setFilterType(e.target.value)}>
          {BET_TYPES.map(t => <option key={t} value={t}>{t || 'All Types'}</option>)}
        </select>
        <select value={filterResult} onChange={e => setFilterResult(e.target.value)}>
          {BET_RESULTS.map(r => <option key={r} value={r}>{r || 'All Results'}</option>)}
        </select>
        <input type="date" value={filterStart} onChange={e => setFilterStart(e.target.value)} placeholder="Start" />
        <input type="date" value={filterEnd}   onChange={e => setFilterEnd(e.target.value)}   placeholder="End"   />
        <button type="submit" className="btn btn-secondary btn-sm">Apply</button>
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => {
          setFilterType(''); setFilterResult(''); setFilterStart(''); setFilterEnd('');
          setTimeout(load, 0);
        }}>Clear</button>
      </form>

      {error && <div className="error-banner">{error}</div>}

      {/* CLV chart */}
      <div className="section">
        <CLVChart bets={bets} />
      </div>

      {/* Performance by type */}
      {byType.length > 0 && (
        <div className="section">
          <h2 className="section-title">Performance by Bet Type</h2>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Type</th>
                  <th>Bets</th>
                  <th>Win%</th>
                  <th>Units</th>
                  <th>Profit</th>
                  <th>ROI</th>
                  <th>Avg CLV</th>
                </tr>
              </thead>
              <tbody>
                {byType.map(row => (
                  <tr key={row.bet_type}>
                    <td><span className="bet-type-tag">{row.bet_type}</span></td>
                    <td>{row.total_bets}</td>
                    <td>{row.win_rate}%</td>
                    <td>{row.units_wagered}</td>
                    <td className={row.profit_units > 0 ? 'text-green' : 'text-red'}>
                      {row.profit_units > 0 ? '+' : ''}{row.profit_units?.toFixed(2)}
                    </td>
                    <td className={row.roi_pct > 0 ? 'text-green' : 'text-red'}>
                      {row.roi_pct > 0 ? '+' : ''}{row.roi_pct}%
                    </td>
                    <td className={row.avg_clv > 0 ? 'text-green' : 'text-red'}>
                      {row.avg_clv > 0 ? '+' : ''}{(row.avg_clv * 100)?.toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Full bet table */}
      <div className="section">
        <h2 className="section-title">All Bets</h2>
        {loading ? (
          <div className="loading">Loading...</div>
        ) : (
          <BetTable bets={bets} showSettle={true} onRefresh={load} />
        )}
      </div>
    </div>
  );
}
