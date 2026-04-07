"""
market/line_shopping.py
Multi-book line shopping utilities.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from config import MIN_EDGE, BOOKS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Odds conversions
# ---------------------------------------------------------------------------

def american_to_decimal(american_odds: float) -> float:
    """Convert American odds to decimal odds."""
    if american_odds is None or np.isnan(american_odds):
        raise ValueError(f"Invalid American odds: {american_odds}")
    if american_odds >= 100:
        return (american_odds / 100.0) + 1.0
    elif american_odds <= -100:
        return (100.0 / abs(american_odds)) + 1.0
    else:
        raise ValueError(
            f"American odds must be >= 100 or <= -100, got {american_odds}"
        )


def decimal_to_american(decimal_odds: float) -> float:
    """Convert decimal odds to American odds."""
    if decimal_odds is None or np.isnan(decimal_odds):
        raise ValueError(f"Invalid decimal odds: {decimal_odds}")
    if decimal_odds < 1.0:
        raise ValueError(f"Decimal odds must be >= 1.0, got {decimal_odds}")
    if decimal_odds >= 2.0:
        return (decimal_odds - 1.0) * 100.0
    else:
        return -100.0 / (decimal_odds - 1.0)


def implied_prob(american_odds: float) -> float:
    """
    Raw implied probability from American odds (includes vig).
    """
    dec = american_to_decimal(american_odds)
    return 1.0 / dec


# ---------------------------------------------------------------------------
# Edge calculation
# ---------------------------------------------------------------------------

def juice_adjusted_edge(model_prob: float, american_odds: float) -> float:
    """
    Compute edge = model_prob - implied_prob(american_odds).

    Returns edge as a decimal (e.g. 0.05 = 5 percentage points).
    The implied probability already includes vig, so the edge is net of juice.
    """
    if not (0.0 < model_prob < 1.0):
        raise ValueError(f"model_prob must be in (0,1), got {model_prob}")
    ip = implied_prob(american_odds)
    return model_prob - ip


# ---------------------------------------------------------------------------
# Best-line finder
# ---------------------------------------------------------------------------

def best_line(
    game_id: str,
    bet_type: str,
    odds_df: pd.DataFrame,
) -> Optional[pd.Series]:
    """
    Return the row with the best (highest payout) available odds for a
    given game and bet type across all books.

    Parameters
    ----------
    game_id  : str  – unique game identifier
    bet_type : str  – e.g. 'ml_home', 'ml_away', 'over', 'under', 'rl_home'
    odds_df  : pd.DataFrame
        Expected columns: game_id, bet_type, book, odds (American)

    Returns
    -------
    pd.Series with the best row, or None if no data found.
    """
    required_cols = {"game_id", "bet_type", "book", "odds"}
    missing = required_cols - set(odds_df.columns)
    if missing:
        raise ValueError(f"odds_df missing columns: {missing}")

    subset = odds_df[
        (odds_df["game_id"] == game_id) & (odds_df["bet_type"] == bet_type)
    ].copy()

    if subset.empty:
        logger.warning(
            "No odds found for game_id=%s bet_type=%s", game_id, bet_type
        )
        return None

    # Convert to decimal for comparison
    subset["decimal_odds"] = subset["odds"].apply(american_to_decimal)
    best_idx = subset["decimal_odds"].idxmax()
    return subset.loc[best_idx]


# ---------------------------------------------------------------------------
# Bulk line shopping
# ---------------------------------------------------------------------------

def line_shop_all(
    games_df: pd.DataFrame,
    odds_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    For every game in games_df and every standard bet type, find the best
    available odds across all books.

    Parameters
    ----------
    games_df : pd.DataFrame  – must have at minimum a 'game_id' column
    odds_df  : pd.DataFrame  – columns: game_id, bet_type, book, odds

    Returns
    -------
    pd.DataFrame with columns:
        game_id, bet_type, best_book, best_odds, decimal_odds, implied_prob
    """
    BET_TYPES = ["ml_home", "ml_away", "over", "under", "rl_home", "rl_away"]

    records = []
    for game_id in games_df["game_id"].unique():
        for bet_type in BET_TYPES:
            row = best_line(game_id, bet_type, odds_df)
            if row is not None:
                dec = american_to_decimal(row["odds"])
                records.append(
                    {
                        "game_id": game_id,
                        "bet_type": bet_type,
                        "best_book": row["book"],
                        "best_odds": row["odds"],
                        "decimal_odds": dec,
                        "implied_prob": 1.0 / dec,
                    }
                )

    if not records:
        return pd.DataFrame(
            columns=[
                "game_id",
                "bet_type",
                "best_book",
                "best_odds",
                "decimal_odds",
                "implied_prob",
            ]
        )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Convenience: full shopping report with model edges
# ---------------------------------------------------------------------------

def line_shop_with_edges(
    games_df: pd.DataFrame,
    odds_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Extend line_shop_all with model probabilities and edges.

    Parameters
    ----------
    predictions_df : pd.DataFrame
        Columns: game_id, bet_type, model_prob

    Returns
    -------
    pd.DataFrame with additional columns: model_prob, edge, has_edge
    """
    best = line_shop_all(games_df, odds_df)
    if best.empty:
        return best

    merged = best.merge(
        predictions_df[["game_id", "bet_type", "model_prob"]],
        on=["game_id", "bet_type"],
        how="left",
    )

    merged["edge"] = merged.apply(
        lambda r: juice_adjusted_edge(r["model_prob"], r["best_odds"])
        if pd.notna(r["model_prob"])
        else np.nan,
        axis=1,
    )
    merged["has_edge"] = merged["edge"] >= MIN_EDGE
    return merged
