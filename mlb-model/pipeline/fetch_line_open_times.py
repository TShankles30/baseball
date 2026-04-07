"""
Monitors when each book opens lines for upcoming games.
Different books open at different times — being there at line open is the
highest-CLV betting window.
"""
from __future__ import annotations
import datetime
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LINE_OPEN_MONITOR_HOURS_BEFORE, MIN_EDGE

logger = logging.getLogger(__name__)

# Approximate hours before first pitch when each book typically opens MLB lines
BOOK_OPEN_PATTERNS = {
    'pinnacle':  72,
    'circa':     72,
    'westgate':  48,
    'betonline': 48,
    'draftkings': 24,
    'fanduel':   24,
    'betmgm':    24,
    'caesars':   18,
    'bovada':    12,
}


def get_expected_open_time(book: str, game_datetime: datetime.datetime) -> datetime.datetime:
    """Returns expected datetime when this book will open a line for this game."""
    hours_before = BOOK_OPEN_PATTERNS.get(book, 24)
    return game_datetime - datetime.timedelta(hours=hours_before)


def get_monitoring_schedule(games_df: pd.DataFrame) -> list[dict]:
    """
    For each game and each book, return when we should start monitoring for
    the opening line.

    Returns list of dicts: {game_id, book, monitor_start, game_datetime}
    """
    schedule = []
    for _, row in games_df.iterrows():
        game_dt = row.get('game_datetime')
        if game_dt is None:
            continue
        if isinstance(game_dt, str):
            game_dt = datetime.datetime.fromisoformat(game_dt)
        for book in BOOK_OPEN_PATTERNS:
            monitor_start = get_expected_open_time(book, game_dt) - datetime.timedelta(hours=2)
            schedule.append({
                'game_id': row.get('game_id', ''),
                'home_team': row.get('home_team', ''),
                'away_team': row.get('away_team', ''),
                'book': book,
                'expected_open': get_expected_open_time(book, game_dt).isoformat(),
                'monitor_start': monitor_start.isoformat(),
                'game_datetime': game_dt.isoformat(),
            })
    return schedule


def check_for_opening_lines(
    games_df: pd.DataFrame,
    prev_snapshot_df: pd.DataFrame | None,
    current_snapshot_df: pd.DataFrame | None,
    model=None,
) -> list[dict]:
    """
    Called after every snapshot_odds() run.
    For each newly detected line: check if model has edge → create alert.

    Parameters
    ----------
    games_df : today's games
    prev_snapshot_df : previous odds snapshot
    current_snapshot_df : current odds snapshot
    model : ensemble model with get_cached_prediction(game_id) method

    Returns
    -------
    list of alert dicts
    """
    if current_snapshot_df is None or current_snapshot_df.empty:
        return []

    from pipeline.fetch_odds import detect_new_lines
    new_lines = detect_new_lines(prev_snapshot_df, current_snapshot_df)
    if new_lines.empty:
        return []

    from market.juice_calculator import devig
    alerts = []

    for _, line in new_lines.iterrows():
        game_id  = line['game_id']
        bet_type = line['bet_type']
        book     = line['book']
        price    = line.get('price', 0)

        # Try to get cached prediction
        prediction = None
        if model is not None and hasattr(model, 'get_cached_prediction'):
            prediction = model.get_cached_prediction(game_id)

        if prediction is None:
            continue

        # Compute edge
        model_prob = prediction.get('home_win_prob', 0.5)
        if 'away' in bet_type:
            model_prob = 1 - model_prob
        if 'over' in bet_type:
            model_prob = prediction.get('over_prob', 0.5)
        if 'under' in bet_type:
            model_prob = prediction.get('under_prob', 0.5)

        mkt_implied = line.get('implied_prob', 0.5) or 0.5
        edge = model_prob - mkt_implied

        if abs(edge) < MIN_EDGE:
            continue

        # Hours until first pitch
        commence = line.get('commence_time', '')
        minutes_until = None
        try:
            gdt = datetime.datetime.fromisoformat(str(commence).replace('Z', '+00:00'))
            now = datetime.datetime.now(tz=datetime.timezone.utc)
            minutes_until = int((gdt - now).total_seconds() / 60)
        except Exception:
            pass

        urgency = 'high' if abs(edge) > 0.05 else 'medium'

        # Estimate expiry: halfway through expected remaining movement window
        expires_at = None
        try:
            if commence:
                gdt = datetime.datetime.fromisoformat(str(commence).replace('Z', '+00:00'))
                expires_at = (gdt - datetime.timedelta(hours=2)).isoformat()
        except Exception:
            pass

        alerts.append({
            'game_id': game_id,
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
        })

    logger.info(f"Opening line alerts generated: {len(alerts)}")
    return alerts
