import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
from config import CLV_BENCHMARK_PRIORITY


def american_to_decimal(american: int) -> float:
    """Convert American odds to decimal odds."""
    american = float(american)
    if american > 0:
        return (american / 100.0) + 1.0
    else:
        return (100.0 / abs(american)) + 1.0


def implied_prob(american: int) -> float:
    """Raw implied probability (includes vig)."""
    dec = american_to_decimal(american)
    return 1.0 / dec


def implied_prob_no_vig(home_odds: int, away_odds: int) -> tuple:
    """
    Remove vig from a two-way market.
    Returns (home_prob_no_vig, away_prob_no_vig).
    """
    home_raw = implied_prob(home_odds)
    away_raw = implied_prob(away_odds)
    total = home_raw + away_raw
    return (home_raw / total, away_raw / total)


def compute_clv(opening_odds: int, closing_odds: int) -> float:
    """
    Compute Closing Line Value (CLV).
    Positive CLV means you beat the closing line (got a better price).
    Returns CLV in percentage points of implied probability.
    e.g. +2.5 means you got 2.5% more implied edge than closing.
    """
    if opening_odds is None or closing_odds is None:
        return 0.0
    opening_prob = implied_prob(opening_odds)
    closing_prob = implied_prob(closing_odds)
    # CLV = closing implied prob - opening implied prob
    # If closing line moved against you (closing is worse), CLV is positive
    clv = closing_prob - opening_prob
    return round(clv * 100, 4)  # Return as percentage points


def get_benchmark_odds(
    game_id: str,
    bet_type: str,
    odds_snapshot_df: pd.DataFrame,
    books: list = CLV_BENCHMARK_PRIORITY,
) -> tuple:
    """
    Find the best benchmark odds for a game/bet_type combo.
    odds_snapshot_df must have columns: game_id, bet_type, book, odds
    Returns (benchmark_odds, book_name, rank) — rank is 1-based priority rank.
    Returns (None, None, None) if no matching odds found.
    """
    if odds_snapshot_df is None or odds_snapshot_df.empty:
        return (None, None, None)

    # Filter to this game and bet type
    mask = (
        (odds_snapshot_df['game_id'] == game_id) &
        (odds_snapshot_df['bet_type'] == bet_type)
    )
    subset = odds_snapshot_df[mask]
    if subset.empty:
        return (None, None, None)

    # Walk through priority list
    for rank, book in enumerate(books, start=1):
        book_rows = subset[subset['book'].str.lower() == book.lower()]
        if not book_rows.empty:
            odds_val = int(book_rows.iloc[0]['odds'])
            return (odds_val, book, rank)

    # Fallback: return first available
    first_row = subset.iloc[0]
    book_name = first_row['book']
    rank = len(books) + 1
    return (int(first_row['odds']), book_name, rank)


def clv_report(bets_df: pd.DataFrame) -> dict:
    """
    Compute a full CLV analysis report from a bets DataFrame.
    Expects columns: clv, bet_type, timing_bucket (at minimum).
    Returns dict with:
      - avg_clv
      - clv_by_bet_type
      - clv_by_timing_bucket
      - clv_positive_rate
    """
    if bets_df is None or bets_df.empty:
        return {
            'avg_clv': None,
            'clv_by_bet_type': {},
            'clv_by_timing_bucket': {},
            'clv_positive_rate': None,
            'n_bets': 0,
        }

    settled = bets_df.dropna(subset=['clv'])
    if settled.empty:
        return {
            'avg_clv': None,
            'clv_by_bet_type': {},
            'clv_by_timing_bucket': {},
            'clv_positive_rate': None,
            'n_bets': 0,
        }

    avg_clv = float(settled['clv'].mean())
    clv_positive_rate = float((settled['clv'] > 0).mean())

    # By bet type
    clv_by_bet_type = {}
    if 'bet_type' in settled.columns:
        for bt, grp in settled.groupby('bet_type'):
            clv_by_bet_type[bt] = {
                'avg_clv': float(grp['clv'].mean()),
                'n': int(len(grp)),
                'positive_rate': float((grp['clv'] > 0).mean()),
            }

    # By timing bucket
    clv_by_timing_bucket = {}
    if 'timing_bucket' in settled.columns:
        for tb, grp in settled.groupby('timing_bucket'):
            clv_by_timing_bucket[str(tb)] = {
                'avg_clv': float(grp['clv'].mean()),
                'n': int(len(grp)),
                'positive_rate': float((grp['clv'] > 0).mean()),
            }

    return {
        'avg_clv': round(avg_clv, 4),
        'clv_by_bet_type': clv_by_bet_type,
        'clv_by_timing_bucket': clv_by_timing_bucket,
        'clv_positive_rate': round(clv_positive_rate, 4),
        'n_bets': int(len(settled)),
    }
