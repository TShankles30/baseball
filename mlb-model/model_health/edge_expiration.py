import pandas as pd
import numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing import Optional, Dict, Any
from config import CLV_EROSION_TRIGGER


def rolling_clv(bets_df: pd.DataFrame, window: int = 100) -> pd.Series:
    """
    Compute rolling average CLV over a sliding window of bets.

    Parameters
    ----------
    bets_df : DataFrame with a 'clv' column (sorted chronologically).
    window : int
        Rolling window size in number of bets.

    Returns
    -------
    pd.Series of rolling mean CLV, indexed same as bets_df.
    """
    if bets_df is None or bets_df.empty or 'clv' not in bets_df.columns:
        return pd.Series(dtype=float)

    settled = bets_df.dropna(subset=['clv']).copy()
    if 'bet_date' in settled.columns:
        settled = settled.sort_values('bet_date')

    return settled['clv'].rolling(window=window, min_periods=max(1, window // 5)).mean()


def detect_edge_expiration(
    bets_df: pd.DataFrame,
    trigger: int = CLV_EROSION_TRIGGER,
) -> bool:
    """
    Return True if the CLV has been negative for the last `trigger` consecutive bets.
    Uses the most recent `trigger` settled bets (with non-null CLV).

    Parameters
    ----------
    bets_df : DataFrame with 'clv' and optionally 'bet_date' columns.
    trigger : int
        Number of consecutive negative-CLV bets to trigger expiration.

    Returns
    -------
    bool: True if edge has expired, False otherwise.
    """
    if bets_df is None or bets_df.empty or 'clv' not in bets_df.columns:
        return False

    settled = bets_df.dropna(subset=['clv']).copy()
    if 'bet_date' in settled.columns:
        settled = settled.sort_values('bet_date')

    if len(settled) < trigger:
        return False

    recent = settled.tail(trigger)
    # All recent CLVs must be negative for expiration to trigger
    return bool((recent['clv'] < 0).all())


def edge_expiration_report(bets_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Full edge expiration analysis.

    Returns dict:
      - edge_expired: bool
      - n_bets_analyzed: int
      - n_settled_with_clv: int
      - avg_clv_all: float
      - avg_clv_recent_50: float
      - avg_clv_recent_100: float
      - clv_positive_rate_all: float
      - clv_positive_rate_recent_50: float
      - rolling_clv_last_20: list of float (last 20 rolling values)
      - consecutive_negative_tail: int (how many of the last N are negative)
      - trend: str ('improving', 'stable', 'declining', 'expired')
      - interpretation: str
    """
    empty_result = {
        'edge_expired': False,
        'n_bets_analyzed': 0,
        'n_settled_with_clv': 0,
        'avg_clv_all': None,
        'avg_clv_recent_50': None,
        'avg_clv_recent_100': None,
        'clv_positive_rate_all': None,
        'clv_positive_rate_recent_50': None,
        'rolling_clv_last_20': [],
        'consecutive_negative_tail': 0,
        'trend': 'unknown',
        'interpretation': 'No data available.',
    }

    if bets_df is None or bets_df.empty:
        return empty_result

    settled = bets_df.dropna(subset=['clv']).copy()
    if 'bet_date' in settled.columns:
        settled = settled.sort_values('bet_date')

    n_total = len(bets_df)
    n_settled = len(settled)

    if n_settled == 0:
        result = empty_result.copy()
        result['n_bets_analyzed'] = n_total
        result['interpretation'] = 'No settled bets with CLV data yet.'
        return result

    avg_clv_all = float(settled['clv'].mean())
    clv_positive_rate_all = float((settled['clv'] > 0).mean())

    # Recent windows
    recent_50 = settled.tail(50) if len(settled) >= 50 else settled
    recent_100 = settled.tail(100) if len(settled) >= 100 else settled
    avg_clv_recent_50 = float(recent_50['clv'].mean())
    avg_clv_recent_100 = float(recent_100['clv'].mean())
    clv_positive_rate_recent_50 = float((recent_50['clv'] > 0).mean())

    # Rolling CLV series
    rolling = rolling_clv(settled, window=20)
    rolling_last_20 = [round(v, 4) for v in rolling.tail(20).tolist() if not np.isnan(v)]

    # Consecutive negative tail
    clv_vals = settled['clv'].values
    consecutive_neg = 0
    for v in reversed(clv_vals):
        if v < 0:
            consecutive_neg += 1
        else:
            break

    # Edge expiration check
    edge_expired = detect_edge_expiration(settled, trigger=CLV_EROSION_TRIGGER)

    # Trend assessment
    if edge_expired:
        trend = 'expired'
    elif consecutive_neg >= CLV_EROSION_TRIGGER // 2:
        trend = 'declining'
    elif avg_clv_recent_50 > avg_clv_recent_100:
        trend = 'improving'
    elif abs(avg_clv_recent_50 - avg_clv_recent_100) < 0.005:
        trend = 'stable'
    else:
        trend = 'declining'

    # Interpretation
    if edge_expired:
        interpretation = (
            f'EDGE EXPIRED: CLV has been negative for {CLV_EROSION_TRIGGER} consecutive bets. '
            f'Stop live betting immediately and retrain the model.'
        )
    elif trend == 'declining':
        interpretation = (
            f'Edge is declining: avg CLV (recent 50) = {avg_clv_recent_50:.3f}, '
            f'{consecutive_neg} consecutive negative CLV bets. Monitor closely.'
        )
    elif trend == 'improving':
        interpretation = (
            f'Edge is improving: recent 50-bet avg CLV = {avg_clv_recent_50:.3f} '
            f'vs 100-bet avg = {avg_clv_recent_100:.3f}.'
        )
    else:
        interpretation = (
            f'Edge is stable. Avg CLV = {avg_clv_all:.3f}, '
            f'positive rate = {clv_positive_rate_all*100:.1f}%.'
        )

    return {
        'edge_expired': edge_expired,
        'n_bets_analyzed': n_total,
        'n_settled_with_clv': n_settled,
        'avg_clv_all': round(avg_clv_all, 4),
        'avg_clv_recent_50': round(avg_clv_recent_50, 4),
        'avg_clv_recent_100': round(avg_clv_recent_100, 4),
        'clv_positive_rate_all': round(clv_positive_rate_all, 4),
        'clv_positive_rate_recent_50': round(clv_positive_rate_recent_50, 4),
        'rolling_clv_last_20': rolling_last_20,
        'consecutive_negative_tail': consecutive_neg,
        'trend': trend,
        'interpretation': interpretation,
    }
