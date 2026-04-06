import React, { useState } from 'react';
import { X } from 'lucide-react';
import { api } from '../api/client';

const BET_TYPES = ['ML_HOME', 'ML_AWAY', 'OVER', 'UNDER', 'F5_OVER', 'F5_UNDER', 'RL_HOME', 'RL_AWAY'];

export default function BetModal({ game, onClose, onSuccess }) {
  const [betType, setBetType]   = useState('ML_HOME');
  const [odds, setOdds]         = useState('');
  const [units, setUnits]       = useState('1');
  const [notes, setNotes]       = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError]       = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!odds) { setError('Odds required'); return; }

    setSubmitting(true);
    setError('');
    try {
      await api.logBet({
        game_id:  game.game_id,
        bet_type: betType,
        odds:     parseInt(odds),
        units:    parseFloat(units) || 1.0,
        notes,
        model_prob: game.prediction?.[betType === 'ML_HOME' ? 'home_win_prob' : betType === 'ML_AWAY' ? 'away_win_prob' : betType === 'OVER' ? 'over_prob' : 'under_prob'] ?? 0.5,
      });
      onSuccess && onSuccess();
      onClose();
    } catch (err) {
      setError(err.response?.data?.error || 'Failed to log bet');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal" onClick={e => e.stopPropagation()}>
        <div className="modal-header">
          <h2>Log Bet — {game.away_team} @ {game.home_team}</h2>
          <button className="icon-btn" onClick={onClose}><X size={20} /></button>
        </div>

        <form onSubmit={handleSubmit} className="modal-form">
          <div className="form-group">
            <label>Bet Type</label>
            <select value={betType} onChange={e => setBetType(e.target.value)}>
              {BET_TYPES.map(t => <option key={t} value={t}>{t}</option>)}
            </select>
          </div>

          <div className="form-group">
            <label>American Odds (e.g. -110, +145)</label>
            <input
              type="number"
              value={odds}
              onChange={e => setOdds(e.target.value)}
              placeholder="-110"
              required
            />
          </div>

          <div className="form-group">
            <label>Units</label>
            <input
              type="number"
              step="0.5"
              min="0.5"
              value={units}
              onChange={e => setUnits(e.target.value)}
            />
          </div>

          <div className="form-group">
            <label>Notes</label>
            <textarea
              value={notes}
              onChange={e => setNotes(e.target.value)}
              placeholder="Optional notes..."
              rows={2}
            />
          </div>

          {error && <div className="form-error">{error}</div>}

          <div className="modal-actions">
            <button type="button" className="btn btn-secondary" onClick={onClose}>Cancel</button>
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting ? 'Logging...' : 'Log Bet'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
