"""
market/arbitrage.py
Arbitrage detection across books.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import ARB_MIN_PROFIT_PCT
from market.line_shopping import american_to_decimal, implied_prob

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core arb helpers
# ---------------------------------------------------------------------------

def _arb_profit_pct(implied_probs: List[float]) -> float:
    """
    For a set of implied probabilities (one per outcome), return profit %.

    profit_pct = (1 - sum_of_implied_probs) / sum_of_implied_probs * 100

    Positive value means arb opportunity exists.
    """
    s = sum(implied_probs)
    if s <= 0:
        return 0.0
    return (1.0 - s) / s * 100.0


def _stake_split(
    implied_probs: List[float], total_stake: float
) -> List[float]:
    """
    Calculate how to split `total_stake` across outcomes to guarantee profit.

    Stake on outcome i = total_stake * (1/decimal_i) / sum(1/decimal_j)
                       = total_stake * implied_prob_i / sum(implied_probs)
    """
    s = sum(implied_probs)
    return [total_stake * ip / s for ip in implied_probs]


# ---------------------------------------------------------------------------
# Two-sided arb: compute_arb_profit
# ---------------------------------------------------------------------------

def compute_arb_profit(
    home_odds: float,
    away_odds: float,
    total_stake: float = 100.0,
) -> Dict:
    """
    Compute profit and optimal stake split for a two-sided arb.

    Parameters
    ----------
    home_odds   : float  – best American odds for home side (any book)
    away_odds   : float  – best American odds for away side (any book)
    total_stake : float  – total amount to wager (default 100)

    Returns
    -------
    dict with keys:
        home_odds, away_odds,
        implied_home, implied_away, total_implied,
        profit_pct, is_arb,
        home_stake, away_stake,
        guaranteed_profit,
        home_payout, away_payout
    """
    ip_home = implied_prob(home_odds)
    ip_away = implied_prob(away_odds)
    total_implied = ip_home + ip_away
    profit_pct = _arb_profit_pct([ip_home, ip_away])
    is_arb = profit_pct > 0

    stakes = _stake_split([ip_home, ip_away], total_stake)
    home_stake, away_stake = stakes[0], stakes[1]

    dec_home = american_to_decimal(home_odds)
    dec_away = american_to_decimal(away_odds)

    home_payout = home_stake * dec_home
    away_payout = away_stake * dec_away
    guaranteed_profit = min(home_payout, away_payout) - total_stake

    return {
        "home_odds": home_odds,
        "away_odds": away_odds,
        "implied_home": round(ip_home, 4),
        "implied_away": round(ip_away, 4),
        "total_implied": round(total_implied, 4),
        "profit_pct": round(profit_pct, 4),
        "is_arb": is_arb,
        "home_stake": round(home_stake, 2),
        "away_stake": round(away_stake, 2),
        "guaranteed_profit": round(guaranteed_profit, 2),
        "home_payout": round(home_payout, 2),
        "away_payout": round(away_payout, 2),
    }


# ---------------------------------------------------------------------------
# Find arb opportunities across the full odds DataFrame
# ---------------------------------------------------------------------------

def find_arbitrage(odds_df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect arbitrage opportunities where the sum of implied probabilities
    across all books for opposing sides is less than 1.

    The function checks two-sided markets (ml_home vs ml_away, over vs under,
    rl_home vs rl_away, f5_home vs f5_away).

    Parameters
    ----------
    odds_df : pd.DataFrame
        Columns: game_id, bet_type, book, odds

    Returns
    -------
    pd.DataFrame with columns:
        game_id, side_a_type, side_b_type,
        side_a_book, side_a_odds, side_b_book, side_b_odds,
        total_implied, profit_pct, is_arb
    """
    required = {"game_id", "bet_type", "book", "odds"}
    missing = required - set(odds_df.columns)
    if missing:
        raise ValueError(f"odds_df missing columns: {missing}")

    PAIRS = [
        ("ml_home", "ml_away"),
        ("over", "under"),
        ("rl_home", "rl_away"),
        ("f5_home", "f5_away"),
        ("f5_over", "f5_under"),
    ]

    records = []

    for game_id, gdf in odds_df.groupby("game_id"):
        for side_a, side_b in PAIRS:
            a_rows = gdf[gdf["bet_type"] == side_a]
            b_rows = gdf[gdf["bet_type"] == side_b]

            if a_rows.empty or b_rows.empty:
                continue

            # Best odds for each side across all books
            a_best_idx = a_rows["odds"].apply(american_to_decimal).idxmax()
            b_best_idx = b_rows["odds"].apply(american_to_decimal).idxmax()

            a_row = a_rows.loc[a_best_idx]
            b_row = b_rows.loc[b_best_idx]

            ip_a = implied_prob(a_row["odds"])
            ip_b = implied_prob(b_row["odds"])
            total_implied = ip_a + ip_b
            profit_pct = _arb_profit_pct([ip_a, ip_b])

            records.append(
                {
                    "game_id": game_id,
                    "side_a_type": side_a,
                    "side_b_type": side_b,
                    "side_a_book": a_row["book"],
                    "side_a_odds": a_row["odds"],
                    "side_b_book": b_row["book"],
                    "side_b_odds": b_row["odds"],
                    "implied_a": round(ip_a, 4),
                    "implied_b": round(ip_b, 4),
                    "total_implied": round(total_implied, 4),
                    "profit_pct": round(profit_pct, 4),
                    "is_arb": profit_pct > 0,
                }
            )

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    return df.sort_values("profit_pct", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Arb report filtered by minimum profit threshold
# ---------------------------------------------------------------------------

def arb_report(
    odds_df: pd.DataFrame,
    min_profit_pct: float = ARB_MIN_PROFIT_PCT,
    total_stake: float = 100.0,
) -> pd.DataFrame:
    """
    Return all current arb opportunities above `min_profit_pct` with
    detailed stake recommendations.

    Parameters
    ----------
    odds_df        : pd.DataFrame  – columns: game_id, bet_type, book, odds
    min_profit_pct : float         – minimum profit % to include (default ARB_MIN_PROFIT_PCT)
    total_stake    : float         – hypothetical total stake for profit calc

    Returns
    -------
    pd.DataFrame with all arb fields plus home_stake, away_stake,
    guaranteed_profit.
    """
    arbs = find_arbitrage(odds_df)
    if arbs.empty:
        logger.info("arb_report: no arb opportunities found")
        return pd.DataFrame()

    filtered = arbs[arbs["profit_pct"] >= min_profit_pct].copy()

    if filtered.empty:
        logger.info(
            "arb_report: no arb opportunities above %.2f%%", min_profit_pct
        )
        return filtered

    # Compute stake splits
    details = []
    for _, row in filtered.iterrows():
        profit_info = compute_arb_profit(
            row["side_a_odds"], row["side_b_odds"], total_stake
        )
        details.append(
            {
                "game_id": row["game_id"],
                "side_a_type": row["side_a_type"],
                "side_b_type": row["side_b_type"],
                "side_a_book": row["side_a_book"],
                "side_a_odds": row["side_a_odds"],
                "side_b_book": row["side_b_book"],
                "side_b_odds": row["side_b_odds"],
                "total_implied": row["total_implied"],
                "profit_pct": row["profit_pct"],
                "side_a_stake": profit_info["home_stake"],
                "side_b_stake": profit_info["away_stake"],
                "guaranteed_profit": profit_info["guaranteed_profit"],
            }
        )

    result = pd.DataFrame(details)
    logger.info(
        "arb_report: %d arb opportunities >= %.2f%%", len(result), min_profit_pct
    )
    return result.sort_values("profit_pct", ascending=False).reset_index(drop=True)
