"""
Betting timing optimization.
Analyzes when bets were placed relative to game time and correlates with CLV.
"""
from __future__ import annotations
import logging

import pandas as pd
import numpy as np

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TIMING_BUCKETS_HOURS

logger = logging.getLogger(__name__)

BUCKET_LABELS = ['0-30m', '30m-1h', '1-2h', '2-4h', '4-8h', '8-12h', '12-24h', '24-48h', '48h+']


def compute_timing_bucket(hours_before_game: float) -> str:
    """
    Classify hours_before_game into a named bucket.

    Examples:
        0.2  → '0-30m'
        0.75 → '30m-1h'
        6.0  → '4-8h'
        50.0 → '48h+'
    """
    if hours_before_game < 0.5:
        return '0-30m'
    if hours_before_game < 1.0:
        return '30m-1h'
    if hours_before_game < 2.0:
        return '1-2h'
    if hours_before_game < 4.0:
        return '2-4h'
    if hours_before_game < 8.0:
        return '4-8h'
    if hours_before_game < 12.0:
        return '8-12h'
    if hours_before_game < 24.0:
        return '12-24h'
    if hours_before_game < 48.0:
        return '24-48h'
    return '48h+'


def clv_by_timing(bets_df: pd.DataFrame) -> dict:
    """
    Returns avg CLV broken down by timing bucket.

    Parameters
    ----------
    bets_df : DataFrame with columns [timing_bucket, clv]

    Returns
    -------
    dict: {bucket_label: avg_clv}
    """
    if bets_df is None or bets_df.empty:
        return {}
    if 'clv' not in bets_df.columns or 'timing_bucket' not in bets_df.columns:
        return {}
    settled = bets_df.dropna(subset=['clv', 'timing_bucket'])
    result = settled.groupby('timing_bucket')['clv'].agg(['mean', 'count']).to_dict('index')
    return {
        bucket: {
            'avg_clv': round(stats['mean'], 4),
            'n_bets': int(stats['count']),
        }
        for bucket, stats in result.items()
    }


def optimal_timing_recommendation(bet_type: str, book: str) -> str:
    """
    Returns a string recommendation for when to place a bet of this type at this book.
    Based on historical CLV patterns.
    """
    sharp_books = {'pinnacle', 'circa', 'westgate'}
    rec_books   = {'draftkings', 'fanduel', 'betmgm', 'caesars', 'bovada'}

    if book in sharp_books:
        return (
            f"Sharp book ({book}): best edge at opening line (48-72h before). "
            "Sharp money corrects quickly — act within 1 hour of line open."
        )
    if book in rec_books:
        if bet_type in ('ml_home', 'ml_away'):
            return (
                f"Recreational book ({book}): ML often soft at open (24h before). "
                "Public money inflates favorites by game day — consider early."
            )
        if bet_type in ('over', 'under'):
            return (
                f"Recreational book ({book}): totals drift with public money. "
                "Unders often better value closer to game time (2-4h)."
            )
    return f"No strong timing preference for {bet_type} at {book}. Monitor CLV."


def opening_line_window_analysis(opening_line_alerts_df: pd.DataFrame, bets_df: pd.DataFrame) -> dict:
    """
    Compares CLV for bets placed within 30 min of line open vs bets placed later.

    Parameters
    ----------
    opening_line_alerts_df : alerts with acted_on=True and resulting_bet_id
    bets_df : all bets with timing_bucket and clv

    Returns
    -------
    dict with opening_window_avg_clv, later_avg_clv, advantage_bps
    """
    if bets_df is None or bets_df.empty:
        return {'opening_window_avg_clv': None, 'later_avg_clv': None, 'advantage_bps': None}

    settled = bets_df.dropna(subset=['clv'])
    opening_bets = settled[settled['timing_bucket'] == '0-30m']
    later_bets   = settled[settled['timing_bucket'] != '0-30m']

    opening_avg = float(opening_bets['clv'].mean()) if not opening_bets.empty else None
    later_avg   = float(later_bets['clv'].mean()) if not later_bets.empty else None
    advantage   = None
    if opening_avg is not None and later_avg is not None:
        advantage = round((opening_avg - later_avg) * 10000, 1)  # basis points

    return {
        'opening_window_avg_clv': round(opening_avg, 4) if opening_avg else None,
        'later_avg_clv': round(later_avg, 4) if later_avg else None,
        'advantage_bps': advantage,
        'n_opening_bets': len(opening_bets),
        'n_later_bets': len(later_bets),
    }
