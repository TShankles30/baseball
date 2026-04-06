import React from 'react';
import { Wind, Thermometer, Droplets, TrendingUp, TrendingDown, Minus } from 'lucide-react';

function EdgeBadge({ edge }) {
  if (edge === null || edge === undefined) return null;
  const pct = (edge * 100).toFixed(1);
  const isPos = edge >= 0.03;
  const isNeg = edge < 0;
  return (
    <span className={`badge ${isPos ? 'badge-value' : isNeg ? 'badge-neg' : 'badge-neutral'}`}>
      {isPos ? '+' : ''}{pct}%
    </span>
  );
}

function WeatherBadge({ weather }) {
  if (!weather) return null;
  const { temperature_f, wind_speed_mph, wind_direction_deg, precipitation_prob, wind_out } = weather;
  return (
    <div className="weather-badges">
      <span className="weather-item">
        <Thermometer size={12} />
        {temperature_f != null ? Math.round(temperature_f) : '--'}°F
      </span>
      <span className="weather-item">
        <Wind size={12} />
        {wind_speed_mph != null ? Math.round(wind_speed_mph) : '--'} mph
        {wind_out ? ' OUT' : ''}
      </span>
      {precipitation_prob > 20 && (
        <span className="weather-item precip">
          <Droplets size={12} />
          {Math.round(precipitation_prob)}%
        </span>
      )}
    </div>
  );
}

function ProbRow({ label, modelProb, marketProb, edge, odds }) {
  return (
    <div className="prob-row">
      <span className="prob-label">{label}</span>
      <span className="prob-model">{modelProb != null ? (modelProb * 100).toFixed(1) + '%' : '--'}</span>
      <span className="prob-market">{marketProb != null ? (marketProb * 100).toFixed(1) + '%' : '--'}</span>
      <span className="prob-odds">{odds != null ? (odds > 0 ? '+' : '') + odds : '--'}</span>
      <EdgeBadge edge={edge} />
    </div>
  );
}

export default function GameCard({ game, onLogBet }) {
  const pred = game.prediction || {};
  const odds = game.odds || {};
  const weather = game.weather || {};

  const hasValue = (edge) => edge != null && edge >= 0.03;

  const valueBets = [];
  if (hasValue(game.edge_ml_home)) valueBets.push('ML HOME');
  if (hasValue(game.edge_ml_away)) valueBets.push('ML AWAY');
  if (hasValue(game.edge_over))    valueBets.push('OVER');
  if (hasValue(game.edge_under))   valueBets.push('UNDER');

  return (
    <div className={`game-card ${valueBets.length > 0 ? 'game-card-value' : ''}`}>
      {/* Header */}
      <div className="game-card-header">
        <div className="matchup">
          <span className="team away">{game.away_team}</span>
          <span className="at">@</span>
          <span className="team home">{game.home_team}</span>
        </div>
        <div className="game-meta">
          <span className="game-date">{game.game_date}</span>
          {valueBets.length > 0 && (
            <span className="value-indicator">VALUE</span>
          )}
        </div>
      </div>

      {/* Pitchers */}
      {(game.home_sp || game.away_sp) && (
        <div className="pitchers">
          <span>{game.away_sp || 'TBD'}</span>
          <span className="vs">vs</span>
          <span>{game.home_sp || 'TBD'}</span>
        </div>
      )}

      {/* Weather */}
      <WeatherBadge weather={weather} />

      {/* Probability table */}
      <div className="prob-table">
        <div className="prob-header">
          <span>Bet</span>
          <span>Model</span>
          <span>Market</span>
          <span>Odds</span>
          <span>Edge</span>
        </div>
        <ProbRow
          label="Home ML"
          modelProb={pred.home_win_prob}
          marketProb={game.mkt_home}
          edge={game.edge_ml_home}
          odds={odds.ml_home}
        />
        <ProbRow
          label="Away ML"
          modelProb={pred.away_win_prob}
          marketProb={game.mkt_away}
          edge={game.edge_ml_away}
          odds={odds.ml_away}
        />
        <ProbRow
          label={`O${odds.total_line || '8.5'}`}
          modelProb={pred.over_prob}
          marketProb={0.5238}
          edge={game.edge_over}
          odds={odds.over_odds || -110}
        />
        <ProbRow
          label={`U${odds.total_line || '8.5'}`}
          modelProb={pred.under_prob}
          marketProb={0.5238}
          edge={game.edge_under}
          odds={odds.under_odds || -110}
        />
      </div>

      {/* Expected runs */}
      {pred.expected_total && (
        <div className="expected-runs">
          Projected: {game.away_team} {pred.away_expected_runs?.toFixed(1)} – {game.home_team} {pred.home_expected_runs?.toFixed(1)}
          <span className="total-proj"> (Total: {pred.expected_total?.toFixed(1)})</span>
        </div>
      )}

      {/* Log bet button */}
      <button className="btn btn-primary log-bet-btn" onClick={() => onLogBet && onLogBet(game)}>
        Log Bet
      </button>
    </div>
  );
}
