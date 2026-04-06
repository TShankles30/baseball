import React, { useState } from 'react';
import { CheckCircle, XCircle, MinusCircle, Clock } from 'lucide-react';
import { api } from '../api/client';

const RESULT_ICONS = {
  WIN:     <CheckCircle size={14} className="text-green" />,
  LOSS:    <XCircle    size={14} className="text-red"   />,
  PUSH:    <MinusCircle size={14} className="text-gray" />,
  PENDING: <Clock      size={14} className="text-yellow"/>,
};

function SettleRow({ bet, onSettled }) {
  const [result, setResult]       = useState('WIN');
  const [closing, setClosing]     = useState('');
  const [saving, setSaving]       = useState(false);
  const [open, setOpen]           = useState(false);

  const handleSettle = async () => {
    setSaving(true);
    try {
      await api.settleBet(bet.id, {
        result,
        closing_odds: closing ? parseInt(closing) : undefined,
      });
      onSettled && onSettled();
    } catch (err) {
      console.error(err);
    } finally {
      setSaving(false);
      setOpen(false);
    }
  };

  if (!open) {
    return (
      <button className="btn btn-xs btn-primary" onClick={() => setOpen(true)}>
        Settle
      </button>
    );
  }

  return (
    <div className="settle-inline">
      <select value={result} onChange={e => setResult(e.target.value)}>
        <option value="WIN">WIN</option>
        <option value="LOSS">LOSS</option>
        <option value="PUSH">PUSH</option>
      </select>
      <input
        type="number"
        placeholder="Close odds"
        value={closing}
        onChange={e => setClosing(e.target.value)}
        style={{ width: 90 }}
      />
      <button className="btn btn-xs btn-primary" onClick={handleSettle} disabled={saving}>
        {saving ? '...' : 'Save'}
      </button>
      <button className="btn btn-xs btn-secondary" onClick={() => setOpen(false)}>✕</button>
    </div>
  );
}

export default function BetTable({ bets, showSettle = false, onRefresh }) {
  if (!bets || bets.length === 0) {
    return <div className="empty-state">No bets found.</div>;
  }

  const handleExport = () => {
    const rows = [
      ['ID', 'Date', 'Type', 'Odds', 'Units', 'Result', 'Profit', 'CLV', 'Notes'],
      ...bets.map(b => [
        b.id, b.bet_date, b.bet_type, b.market_odds_bet,
        b.bet_units, b.result, b.profit_units ?? '', b.clv ?? '', b.notes ?? '',
      ]),
    ];
    const csv = rows.map(r => r.join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv' });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement('a');
    a.href = url; a.download = 'bets.csv'; a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="bet-table-wrap">
      <div className="bet-table-toolbar">
        <span className="bet-count">{bets.length} bet{bets.length !== 1 ? 's' : ''}</span>
        <button className="btn btn-secondary btn-sm" onClick={handleExport}>Export CSV</button>
      </div>
      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>Date</th>
              <th>Type</th>
              <th>Odds</th>
              <th>Model%</th>
              <th>Units</th>
              <th>Result</th>
              <th>Profit</th>
              <th>CLV</th>
              {showSettle && <th>Action</th>}
            </tr>
          </thead>
          <tbody>
            {bets.map(bet => (
              <tr key={bet.id} className={`bet-row bet-${bet.result?.toLowerCase()}`}>
                <td>{bet.bet_date}</td>
                <td><span className="bet-type-tag">{bet.bet_type}</span></td>
                <td>{bet.market_odds_bet > 0 ? '+' : ''}{bet.market_odds_bet}</td>
                <td>{bet.model_prob != null ? (bet.model_prob * 100).toFixed(1) + '%' : '--'}</td>
                <td>{bet.bet_units}</td>
                <td>
                  <span className={`result-cell result-${bet.result?.toLowerCase()}`}>
                    {RESULT_ICONS[bet.result]} {bet.result}
                  </span>
                </td>
                <td className={bet.profit_units > 0 ? 'text-green' : bet.profit_units < 0 ? 'text-red' : ''}>
                  {bet.profit_units != null ? (bet.profit_units > 0 ? '+' : '') + bet.profit_units.toFixed(2) : '--'}
                </td>
                <td className={bet.clv > 0 ? 'text-green' : bet.clv < 0 ? 'text-red' : ''}>
                  {bet.clv != null ? (bet.clv > 0 ? '+' : '') + (bet.clv * 100).toFixed(1) + '%' : '--'}
                </td>
                {showSettle && bet.result === 'PENDING' && (
                  <td><SettleRow bet={bet} onSettled={onRefresh} /></td>
                )}
                {showSettle && bet.result !== 'PENDING' && <td />}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
