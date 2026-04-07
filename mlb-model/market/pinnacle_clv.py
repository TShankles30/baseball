"""
market/pinnacle_clv.py
Closing Line Value (CLV) calculations using Pinnacle as the gold standard,
falling back through CLV_BENCHMARK_PRIORITY when Pinnacle is unavailable.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from config import CLV_BENCHMARK_PRIORITY
from market.line_shopping import american_to_decimal, implied_prob

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Closing line retrieval
# ---------------------------------------------------------------------------

def get_closing_line(
    game_id: str,
    bet_type: str,
    odds_log_df: pd.DataFrame,
    book: str,
) -> Optional[float]:
    """
    Return the closing-line American odds for a specific book, game, and bet type.

    The 'closing' line is the row with the latest snapshot_time before the
    game started (or the last row available for that game).

    Parameters
    ----------
    game_id     : str
    bet_type    : str  – e.g. 'ml_home', 'over'
    odds_log_df : pd.DataFrame
        Columns: game_id, bet_type, book, odds, snapshot_time
    book        : str  – which book to query

    Returns
    -------
    float (American odds) or None if not found.
    """
    required = {"game_id", "bet_type", "book", "odds", "snapshot_time"}
    missing = required - set(odds_log_df.columns)
    if missing:
        raise ValueError(f"odds_log_df missing columns: {missing}")

    subset = odds_log_df[
        (odds_log_df["game_id"] == game_id)
        & (odds_log_df["bet_type"] == bet_type)
        & (odds_log_df["book"] == book)
    ].copy()

    if subset.empty:
        return None

    subset = subset.sort_values("snapshot_time", ascending=False)
    return float(subset.iloc[0]["odds"])


def get_pinnacle_closing(
    game_id: str,
    bet_type: str,
    odds_log_df: pd.DataFrame,
) -> Tuple[Optional[float], Optional[str]]:
    """
    Return the Pinnacle closing line for a game/bet_type, falling back
    through CLV_BENCHMARK_PRIORITY if Pinnacle is unavailable.

    Parameters
    ----------
    game_id     : str
    bet_type    : str
    odds_log_df : pd.DataFrame  – full odds log with snapshot_time column

    Returns
    -------
    (closing_odds, book_used)
        closing_odds : float (American) or None if nothing found
        book_used    : str – name of book whose line was used, or None
    """
    for book in CLV_BENCHMARK_PRIORITY:
        closing = get_closing_line(game_id, bet_type, odds_log_df, book)
        if closing is not None:
            if book != CLV_BENCHMARK_PRIORITY[0]:
                logger.info(
                    "get_pinnacle_closing: Pinnacle unavailable for %s/%s; "
                    "using %s as benchmark",
                    game_id, bet_type, book,
                )
            return closing, book

    logger.warning(
        "get_pinnacle_closing: no closing line found for %s/%s in any benchmark book",
        game_id, bet_type,
    )
    return None, None


# ---------------------------------------------------------------------------
# CLV computation
# ---------------------------------------------------------------------------

def compute_pinnacle_clv(
    bet_odds: float,
    pinnacle_closing: float,
    bet_type: str = "moneyline",
) -> dict:
    """
    Compute Closing Line Value (CLV) of a bet relative to the benchmark
    closing line.

    CLV measures whether you beat the closing line — positive CLV means
    you got better odds than the market closed at, which is a strong
    indicator of long-run profitability.

    Parameters
    ----------
    bet_odds        : float  – American odds at time of bet
    pinnacle_closing: float  – American odds at close (benchmark book)
    bet_type        : str    – label only (does not change calculation)

    Returns
    -------
    dict with keys:
        bet_odds, closing_odds,
        bet_implied, closing_implied,
        clv_raw       – (closing_implied - bet_implied) / closing_implied
        clv_decimal   – decimal_bet / decimal_closing - 1
        clv_american  – bet_odds - pinnacle_closing (raw pts)
        beat_closing  – bool
    """
    if bet_odds is None or pinnacle_closing is None:
        raise ValueError("bet_odds and pinnacle_closing must not be None")

    bet_dec = american_to_decimal(bet_odds)
    closing_dec = american_to_decimal(pinnacle_closing)

    bet_ip = 1.0 / bet_dec
    closing_ip = 1.0 / closing_dec

    # CLV as a fraction of closing implied prob
    # Positive means we got a better price than closing
    clv_raw = (closing_ip - bet_ip) / closing_ip

    # Decimal odds ratio: how much better our odds were vs closing
    clv_decimal = (bet_dec / closing_dec) - 1.0

    # Raw American-odds difference
    clv_american = bet_odds - pinnacle_closing

    return {
        "bet_odds": bet_odds,
        "closing_odds": pinnacle_closing,
        "bet_type": bet_type,
        "bet_implied": round(bet_ip, 4),
        "closing_implied": round(closing_ip, 4),
        "clv_raw": round(clv_raw, 4),
        "clv_decimal": round(clv_decimal, 4),
        "clv_american": round(clv_american, 1),
        "beat_closing": clv_decimal > 0,
    }


# ---------------------------------------------------------------------------
# Batch CLV computation
# ---------------------------------------------------------------------------

def compute_batch_clv(
    bets_df: pd.DataFrame,
    odds_log_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute CLV for a batch of bets.

    Parameters
    ----------
    bets_df     : pd.DataFrame
        Columns: bet_id, game_id, bet_type, bet_odds (American), book
    odds_log_df : pd.DataFrame
        Columns: game_id, bet_type, book, odds, snapshot_time

    Returns
    -------
    pd.DataFrame with original bet columns plus CLV fields appended.
    """
    required_bets = {"bet_id", "game_id", "bet_type", "bet_odds"}
    missing = required_bets - set(bets_df.columns)
    if missing:
        raise ValueError(f"bets_df missing columns: {missing}")

    results = []
    for _, bet in bets_df.iterrows():
        closing, book_used = get_pinnacle_closing(
            bet["game_id"], bet["bet_type"], odds_log_df
        )
        if closing is None:
            clv_row = {
                "bet_id": bet["bet_id"],
                "closing_odds": None,
                "benchmark_book": None,
                "clv_raw": None,
                "clv_decimal": None,
                "clv_american": None,
                "beat_closing": None,
            }
        else:
            clv = compute_pinnacle_clv(bet["bet_odds"], closing, bet["bet_type"])
            clv_row = {
                "bet_id": bet["bet_id"],
                "closing_odds": closing,
                "benchmark_book": book_used,
                "clv_raw": clv["clv_raw"],
                "clv_decimal": clv["clv_decimal"],
                "clv_american": clv["clv_american"],
                "beat_closing": clv["beat_closing"],
            }
        results.append(clv_row)

    clv_df = pd.DataFrame(results)
    return bets_df.merge(clv_df, on="bet_id", how="left")
