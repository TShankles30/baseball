import { useState, useEffect } from 'react';
import axios from 'axios';
import GameCard from '../components/GameCard';
import BetModal from '../components/BetModal';

export default function GameList() {
  const [games, setGames] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [betModal, setBetModal] = useState(null);
  const [filters, setFilters] = useState({ valueOnly: false, betType: 'all', search: '' });

  useEffect(() => {
    axios.get('/api/games/today')
      .then(r => { setGames(r.data.games || []); setLoading(false); })
      .catch(e => { setError(e.message); setLoading(false); });
  }, []);

  const filtered = games.filter(g => {
    if (filters.valueOnly && (!g.value_bets || g.value_bets.length === 0)) return false;
    if (filters.betType !== 'all' && g.value_bets) {
      if (!g.value_bets.some(b => b.bet_type && b.bet_type.includes(filters.betType))) return false;
    }
    if (filters.search) {
      const s = filters.search.toLowerCase();
      if (!(g.home_team?.toLowerCase().includes(s) || g.away_team?.toLowerCase().includes(s))) return false;
    }
    return true;
  }).sort((a, b) => {
    const aEdge = Math.max(...(a.value_bets || []).map(b => b.edge || 0), 0);
    const bEdge = Math.max(...(b.value_bets || []).map(b => b.edge || 0), 0);
    return bEdge - aEdge;
  });

  const styles = {
    container: { maxWidth: 900, margin: '0 auto', padding: '20px 16px' },
    filterBar: { display: 'flex', gap: 12, marginBottom: 20, flexWrap: 'wrap', alignItems: 'center' },
    filterBtn: (active) => ({
      padding: '6px 14px', borderRadius: 6, border: 'none', cursor: 'pointer', fontSize: 13,
      background: active ? '#6366f1' : '#e5e7eb', color: active ? '#fff' : '#374151',
    }),
    select: { padding: '6px 10px', borderRadius: 6, border: '1px solid #d1d5db', fontSize: 13 },
    input: { padding: '6px 10px', borderRadius: 6, border: '1px solid #d1d5db', fontSize: 13, minWidth: 180 },
    count: { fontSize: 13, color: '#6b7280', marginLeft: 'auto' },
    empty: { textAlign: 'center', padding: 60, color: '#9ca3af' },
  };

  if (loading) return <div style={styles.container}>Loading games...</div>;
  if (error) return <div style={styles.container}><span style={{color:'red'}}>Error: {error}</span></div>;

  return (
    <div style={styles.container}>
      <h2 style={{ marginBottom: 16 }}>Today's Games</h2>
      <div style={styles.filterBar}>
        <button style={styles.filterBtn(filters.valueOnly)} onClick={() => setFilters(f => ({...f, valueOnly: !f.valueOnly}))}>
          Value Bets Only
        </button>
        <select style={styles.select} value={filters.betType} onChange={e => setFilters(f => ({...f, betType: e.target.value}))}>
          <option value="all">All Types</option>
          <option value="ml">Moneyline</option>
          <option value="rl">Run Line</option>
          <option value="over">Over</option>
          <option value="under">Under</option>
          <option value="f5">F5</option>
        </select>
        <input style={styles.input} placeholder="Search team..." value={filters.search}
          onChange={e => setFilters(f => ({...f, search: e.target.value}))} />
        <span style={styles.count}>{filtered.length} of {games.length} games</span>
      </div>
      {filtered.length === 0
        ? <div style={styles.empty}>No games match your filters.</div>
        : filtered.map(g => (
            <GameCard key={g.game_id || g.id} game={g} onBet={prefill => setBetModal(prefill)} />
          ))
      }
      {betModal && <BetModal isOpen={true} onClose={() => setBetModal(null)} prefill={betModal} />}
    </div>
  );
}
