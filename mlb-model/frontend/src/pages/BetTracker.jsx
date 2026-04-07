import { useState, useEffect } from 'react';
import axios from 'axios';
import StatProgressBar from '../components/StatProgressBar';

export default function BetTracker() {
  const [bets, setBets] = useState([]);
  const [loading, setLoading] = useState(true);
  const [filters, setFilters] = useState({ paper: 'all', betType: 'all', result: 'all', startDate: '', endDate: '' });

  useEffect(() => {
    const params = {};
    if (filters.paper !== 'all') params.paper = filters.paper === 'paper' ? 'true' : 'false';
    axios.get('/api/bets', { params })
      .then(r => { setBets(r.data.bets || []); setLoading(false); })
      .catch(() => setLoading(false));
  }, [filters.paper]);

  const filtered = bets.filter(b => {
    if (filters.betType !== 'all' && b.bet_type && !b.bet_type.includes(filters.betType)) return false;
    if (filters.result !== 'all' && b.result !== filters.result) return false;
    if (filters.startDate && b.bet_date < filters.startDate) return false;
    if (filters.endDate && b.bet_date > filters.endDate) return false;
    return true;
  });

  const settled = filtered.filter(b => ['WIN', 'LOSS', 'PUSH'].includes(b.result));
  const wins = settled.filter(b => b.result === 'WIN').length;
  const winRate = settled.length > 0 ? (wins / settled.length * 100).toFixed(1) : '—';
  const clvBets = filtered.filter(b => b.clv != null);
  const avgClv = clvBets.length > 0 ? (clvBets.reduce((s, b) => s + b.clv, 0) / clvBets.length * 100).toFixed(2) : '—';
  const roi = settled.length > 0
    ? (settled.reduce((s, b) => s + (b.result === 'WIN' ? b.units * (b.odds > 0 ? b.odds/100 : 100/Math.abs(b.odds)) : b.result === 'LOSS' ? -b.units : 0), 0)).toFixed(2)
    : '—';
  const totalUnits = settled.reduce((s, b) => s + (b.units || 0), 0).toFixed(1);

  const s = {
    container: { maxWidth: 1000, margin: '0 auto', padding: '20px 16px' },
    filterBar: { display: 'flex', gap: 10, marginBottom: 16, flexWrap: 'wrap', alignItems: 'center' },
    select: { padding: '6px 10px', borderRadius: 6, border: '1px solid #d1d5db', fontSize: 13 },
    input: { padding: '6px 10px', borderRadius: 6, border: '1px solid #d1d5db', fontSize: 13 },
    statsRow: { display: 'flex', gap: 16, marginBottom: 20, flexWrap: 'wrap' },
    stat: { background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: 8, padding: '12px 20px', textAlign: 'center', minWidth: 120 },
    statValue: { fontSize: 22, fontWeight: 800, color: '#6366f1' },
    statLabel: { fontSize: 11, color: '#6b7280' },
    tableWrap: { overflowX: 'auto', background: '#fff', borderRadius: 8, border: '1px solid #e5e7eb' },
    table: { width: '100%', borderCollapse: 'collapse', fontSize: 13 },
    th: { background: '#f8fafc', padding: '10px 12px', textAlign: 'left', fontSize: 12, color: '#374151', borderBottom: '2px solid #e5e7eb' },
    td: { padding: '10px 12px', borderBottom: '1px solid #f3f4f6' },
    resultBadge: (r) => ({
      display: 'inline-block', padding: '2px 8px', borderRadius: 4, fontSize: 11, fontWeight: 700,
      background: r === 'WIN' ? '#d1fae5' : r === 'LOSS' ? '#fee2e2' : r === 'PUSH' ? '#fef3c7' : '#f3f4f6',
      color: r === 'WIN' ? '#065f46' : r === 'LOSS' ? '#991b1b' : r === 'PUSH' ? '#92400e' : '#6b7280',
    }),
  };

  if (loading) return <div style={s.container}>Loading bets...</div>;

  return (
    <div style={s.container}>
      <h2 style={{ marginBottom: 16 }}>Bet Tracker</h2>

      {/* Summary stats */}
      <div style={s.statsRow}>
        {[
          { label: 'Win Rate', value: `${winRate}%` },
          { label: 'Avg CLV', value: `${avgClv}%`, color: Number(avgClv) > 0 ? '#10b981' : '#ef4444' },
          { label: 'P&L (units)', value: roi },
          { label: 'Total Wagered', value: `${totalUnits}u` },
          { label: 'Settled', value: settled.length },
        ].map(({ label, value, color }) => (
          <div key={label} style={s.stat}>
            <div style={{ ...s.statValue, color: color || '#6366f1' }}>{value}</div>
            <div style={s.statLabel}>{label}</div>
          </div>
        ))}
      </div>

      {/* Filters */}
      <div style={s.filterBar}>
        <select style={s.select} value={filters.paper} onChange={e => setFilters(f => ({...f, paper: e.target.value}))}>
          <option value="all">All Bets</option>
          <option value="paper">Paper Only</option>
          <option value="live">Live Only</option>
        </select>
        <select style={s.select} value={filters.betType} onChange={e => setFilters(f => ({...f, betType: e.target.value}))}>
          <option value="all">All Types</option>
          <option value="ml">Moneyline</option>
          <option value="rl">Run Line</option>
          <option value="over">Over</option>
          <option value="under">Under</option>
          <option value="f5">F5</option>
          <option value="k_">K Props</option>
        </select>
        <select style={s.select} value={filters.result} onChange={e => setFilters(f => ({...f, result: e.target.value}))}>
          <option value="all">All Results</option>
          <option value="WIN">Win</option>
          <option value="LOSS">Loss</option>
          <option value="PUSH">Push</option>
          <option value="pending">Pending</option>
        </select>
        <input style={s.input} type="date" value={filters.startDate} onChange={e => setFilters(f => ({...f, startDate: e.target.value}))} />
        <input style={s.input} type="date" value={filters.endDate} onChange={e => setFilters(f => ({...f, endDate: e.target.value}))} />
        <span style={{ fontSize: 13, color: '#6b7280', marginLeft: 'auto' }}>{filtered.length} bets</span>
      </div>

      {/* Table */}
      <div style={s.tableWrap}>
        <table style={s.table}>
          <thead>
            <tr>
              {['Date', 'Game', 'Type', 'Odds', 'Units', 'Result', 'CLV', 'Benchmark', 'Timing', 'Paper'].map(h => (
                <th key={h} style={s.th}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0
              ? <tr><td colSpan={10} style={{ ...s.td, textAlign: 'center', color: '#9ca3af' }}>No bets match filters.</td></tr>
              : filtered.slice(0, 100).map((b, i) => (
                <tr key={i}>
                  <td style={s.td}>{b.bet_date?.split('T')[0] || '—'}</td>
                  <td style={s.td}>{b.away_team || '?'} @ {b.home_team || '?'}</td>
                  <td style={s.td}>{b.bet_type}</td>
                  <td style={s.td}>{b.odds > 0 ? `+${b.odds}` : b.odds}</td>
                  <td style={s.td}>{b.units}</td>
                  <td style={s.td}><span style={s.resultBadge(b.result)}>{b.result || 'pending'}</span></td>
                  <td style={s.td} style={{ color: b.clv > 0 ? '#10b981' : b.clv < 0 ? '#ef4444' : undefined }}>
                    {b.clv != null ? `${(b.clv*100).toFixed(2)}%` : '—'}
                  </td>
                  <td style={s.td}>{b.benchmark_book || '—'}</td>
                  <td style={s.td}>{b.timing_bucket || '—'}</td>
                  <td style={s.td}>{b.is_paper ? '📄' : '💰'}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>

      <div style={{ marginTop: 20 }}>
        <StatProgressBar totalBets={filtered.length} />
      </div>
    </div>
  );
}
