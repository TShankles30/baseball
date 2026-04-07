"""
Opening line alerts: fires when a fresh line appears AND model has edge.
This is the highest-CLV betting window — before sharp correction.
"""
from __future__ import annotations
import datetime
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MIN_EDGE

logger = logging.getLogger(__name__)


def process_opening_line_alerts(
    new_lines_df: pd.DataFrame | None,
    model_predictions_cache: dict,
    db_session=None,
) -> list[dict]:
    """
    For each newly detected line, check model edge and create alerts.

    Parameters
    ----------
    new_lines_df : rows from detect_new_lines() — newly appeared lines
    model_predictions_cache : {game_id: prediction_dict}
    db_session : SQLAlchemy session for logging alerts to DB

    Returns
    -------
    list of alert dicts
    """
    if new_lines_df is None or new_lines_df.empty:
        return []

    from market.juice_calculator import devig

    alerts = []
    for _, line in new_lines_df.iterrows():
        game_id  = line.get('game_id', '')
        bet_type = line.get('bet_type', '')
        book     = line.get('book', '')
        price    = line.get('price', 0)
        commence = line.get('commence_time', '')

        prediction = model_predictions_cache.get(game_id)
        if prediction is None:
            continue

        # Map bet_type to model probability
        prob_map = {
            'ml_home': prediction.get('home_win_prob', 0.5),
            'ml_away': prediction.get('away_win_prob', 0.5),
            'over':    prediction.get('over_prob', 0.5),
            'under':   prediction.get('under_prob', 0.5),
            'rl_home': prediction.get('home_win_prob', 0.5),
            'rl_away': prediction.get('away_win_prob', 0.5),
            'f5_home': prediction.get('f5_home_prob', 0.5),
            'f5_away': prediction.get('f5_away_prob', 0.5),
        }
        model_prob = prob_map.get(bet_type, prediction.get('home_win_prob', 0.5))

        # Juice-adjusted edge
        mkt_implied = line.get('implied_prob', 0.5) or 0.5
        edge = float(model_prob) - float(mkt_implied)

        if abs(edge) < MIN_EDGE:
            continue

        # Time until first pitch
        minutes_until = None
        expires_at = None
        try:
            gdt = datetime.datetime.fromisoformat(str(commence).replace('Z', '+00:00'))
            now = datetime.datetime.now(tz=datetime.timezone.utc)
            minutes_until = int((gdt - now).total_seconds() / 60)
            expires_at = (gdt - datetime.timedelta(hours=1)).isoformat()
        except Exception:
            pass

        urgency = 'high' if abs(edge) >= 0.05 else 'medium'

        alert = {
            'game_id': game_id,
            'game_datetime': commence,
            'home_team': line.get('home_team', ''),
            'away_team': line.get('away_team', ''),
            'bet_type': bet_type,
            'book': book,
            'opening_odds': int(price) if price else None,
            'model_prob': round(float(model_prob), 4),
            'juice_adjusted_edge': round(float(edge), 4),
            'minutes_until_first_pitch': minutes_until,
            'urgency': urgency,
            'expires_at': expires_at,
            'alert_type': 'OPENING_LINE',
        }
        alerts.append(alert)

        # Persist to DB
        if db_session is not None:
            try:
                from tracker.db import OpeningLineAlert
                db_alert = OpeningLineAlert(
                    game_id=game_id,
                    bet_type=bet_type,
                    book=book,
                    opening_odds=int(price) if price else None,
                    model_prob=float(model_prob),
                    juice_adjusted_edge=float(edge),
                    home_team=line.get('home_team', ''),
                    away_team=line.get('away_team', ''),
                    urgency=urgency,
                )
                db_session.add(db_alert)
                db_session.commit()
                alert['db_id'] = db_alert.id
            except Exception as e:
                logger.warning(f"Failed to persist alert to DB: {e}")

    logger.info(f"Opening line alerts processed: {len(alerts)} alerts generated")
    return alerts


def opening_line_historical_analysis(bets_df: pd.DataFrame) -> dict:
    """
    Among all settled bets, what % were placed within 30 min of line open?
    Compare avg CLV for opening-window bets vs later bets.
    """
    if bets_df is None or bets_df.empty:
        return {}
    settled = bets_df.dropna(subset=['clv'])
    if 'timing_bucket' not in settled.columns:
        return {}

    opening = settled[settled['timing_bucket'] == '0-30m']
    later   = settled[settled['timing_bucket'] != '0-30m']

    return {
        'pct_bets_at_opening': round(len(opening) / len(settled), 4) if len(settled) > 0 else 0,
        'avg_clv_opening_window': round(float(opening['clv'].mean()), 4) if not opening.empty else None,
        'avg_clv_later': round(float(later['clv'].mean()), 4) if not later.empty else None,
        'opening_advantage_bps': round(
            (float(opening['clv'].mean()) - float(later['clv'].mean())) * 10000, 1
        ) if not opening.empty and not later.empty else None,
        'n_opening_bets': len(opening),
        'n_later_bets': len(later),
    }
