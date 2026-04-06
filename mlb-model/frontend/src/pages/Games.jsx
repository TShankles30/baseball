import React, { useEffect, useState } from 'react';
import { format } from 'date-fns';
import { ChevronLeft, ChevronRight, RefreshCw } from 'lucide-react';
import { api } from '../api/client';
import GameCard from '../components/GameCard';
import BetModal from '../components/BetModal';

export default function Games() {
  const today = format(new Date(), 'yyyy-MM-dd');
  const [date,        setDate]        = useState(today);
  const [games,       setGames]       = useState([]);
  const [loading,     setLoading]     = useState(true);
  const [error,       setError]       = useState('');
  const [selectedGame, setSelectedGame] = useState(null);

  const load = async (d) => {
    setLoading(true);
    setError('');
    try {
      const res = await api.getGamesByDate(d);
      setGames(res.data.games || []);
    } catch {
      setError('Could not load games. Is the API server running?');
      setGames([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { load(date); }, [date]);

  const shiftDate = (days) => {
    const d = new Date(date);
    d.setDate(d.getDate() + days);
    setDate(format(d, 'yyyy-MM-dd'));
  };

  const displayDate = date === today ? 'Today' : date;

  return (
    <div className="page">
      {/* Date Nav */}
      <div className="date-nav">
        <button className="icon-btn" onClick={() => shiftDate(-1)}>
          <ChevronLeft size={20} />
        </button>
        <div className="date-display">
          <input
            type="date"
            value={date}
            onChange={e => setDate(e.target.value)}
            className="date-input"
          />
          <span className="date-label">{displayDate}</span>
        </div>
        <button className="icon-btn" onClick={() => shiftDate(1)}>
          <ChevronRight size={20} />
        </button>
        <button className="icon-btn" onClick={() => load(date)} title="Refresh">
          <RefreshCw size={16} />
        </button>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {loading ? (
        <div className="loading">Loading games...</div>
      ) : games.length === 0 ? (
        <div className="empty-state">
          No games found for {date}.
          <br />
          <small>Run the pipeline or check the API connection.</small>
        </div>
      ) : (
        <div className="games-grid">
          {games.map(game => (
            <GameCard
              key={game.game_id}
              game={game}
              onLogBet={g => setSelectedGame(g)}
            />
          ))}
        </div>
      )}

      {selectedGame && (
        <BetModal
          game={selectedGame}
          onClose={() => setSelectedGame(null)}
          onSuccess={() => {
            setSelectedGame(null);
          }}
        />
      )}
    </div>
  );
}
