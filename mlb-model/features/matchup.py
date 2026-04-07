"""
Pitcher vs batter handedness matchup features: platoon-adjusted wRC+
and lineup construction impact.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# League-average wRC+ is by definition 100.
LEAGUE_AVG_WRC = 100.0

# Platoon penalty/boost constants (wRC+ points) when actual split data
# is unavailable. Based on historical MLB platoon splits.
PLATOON_BOOST_SAME_HAND = -8.0   # batter disadvantaged (same-hand matchup)
PLATOON_BOOST_OPP_HAND = 8.0    # batter advantaged (opposite-hand matchup)


def platoon_adjusted_wrc(
    lineup_df: pd.DataFrame,
    sp_hand: str,
    stats_df: pd.DataFrame,
) -> float:
    """
    Compute a lineup's platoon-adjusted weighted Runs Created Plus (wRC+)
    against a specific starting pitcher handedness.

    For each batter in the lineup, the function looks up their wRC+ vs the
    opposing pitcher's hand from stats_df. If the split is unavailable, a
    platoon adjustment is applied to their overall wRC+.

    Args:
        lineup_df: DataFrame with at minimum:
            - player_id (int/str): Batter identifier.
            - batting_order (int): 1-9 lineup position.
            Optional: hand (str) - batter handedness ('L', 'R', 'S').
        sp_hand: Starting pitcher handedness ('L' or 'R').
        stats_df: DataFrame with player stats including:
            - player_id
            - wrc_plus (overall wRC+)
            - wrc_plus_vs_L (wRC+ vs LHP, optional)
            - wrc_plus_vs_R (wRC+ vs RHP, optional)
            - hand (batter handedness, optional)

    Returns:
        Lineup's weighted average platoon-adjusted wRC+ (float).
        Returns LEAGUE_AVG_WRC (100.0) if inputs are insufficient.
    """
    if lineup_df is None or lineup_df.empty:
        logger.warning("platoon_adjusted_wrc: empty lineup_df, returning league average")
        return LEAGUE_AVG_WRC

    if sp_hand not in ("L", "R"):
        logger.warning(
            "platoon_adjusted_wrc: invalid sp_hand '%s', returning league average", sp_hand
        )
        return LEAGUE_AVG_WRC

    wrc_col_vs_hand = f"wrc_plus_vs_{sp_hand}"
    wrc_values: list[float] = []

    for _, batter in lineup_df.iterrows():
        pid = batter.get("player_id")

        # Look up player stats
        player_stats: Optional[pd.Series] = None
        if stats_df is not None and not stats_df.empty and pid is not None:
            match = stats_df[stats_df["player_id"] == pid]
            if not match.empty:
                player_stats = match.iloc[0]

        if player_stats is not None:
            # Prefer split-specific wRC+
            if wrc_col_vs_hand in player_stats.index and not pd.isna(
                player_stats[wrc_col_vs_hand]
            ):
                wrc_values.append(float(player_stats[wrc_col_vs_hand]))
                continue

            # Fall back to overall wRC+ with platoon adjustment
            overall_wrc = float(player_stats.get("wrc_plus", LEAGUE_AVG_WRC) or LEAGUE_AVG_WRC)
            batter_hand = str(player_stats.get("hand", batter.get("hand", "R")) or "R")
        else:
            overall_wrc = LEAGUE_AVG_WRC
            batter_hand = str(batter.get("hand", "R") or "R")

        # Switch-hitters face opposite-hand always (advantage)
        if batter_hand == "S":
            adj_wrc = overall_wrc + PLATOON_BOOST_OPP_HAND
        elif batter_hand == sp_hand:
            # Same hand = platoon disadvantage
            adj_wrc = overall_wrc + PLATOON_BOOST_SAME_HAND
        else:
            # Opposite hand = platoon advantage
            adj_wrc = overall_wrc + PLATOON_BOOST_OPP_HAND

        wrc_values.append(adj_wrc)

    if not wrc_values:
        return LEAGUE_AVG_WRC

    # Weight positions 1-5 slightly more (higher plate appearances)
    batting_orders = lineup_df.get("batting_order", pd.Series(range(1, len(wrc_values) + 1)))
    weights = [1.15 if (int(bo) if pd.notna(bo) else 9) <= 5 else 0.90
               for bo in batting_orders]

    if len(weights) != len(wrc_values):
        weights = [1.0] * len(wrc_values)

    weighted_avg = float(np.average(wrc_values, weights=weights))
    logger.debug(
        "platoon_adjusted_wrc: sp_hand=%s n_batters=%d avg_wrc=%.1f",
        sp_hand, len(wrc_values), weighted_avg,
    )
    return round(weighted_avg, 2)


def matchup_edge(
    home_wrc_vs_hand: float,
    away_wrc_vs_hand: float,
) -> float:
    """
    Compute the net matchup edge as the difference between home and away
    platoon-adjusted wRC+ values.

    A positive value favors the home offense; negative favors the away offense.
    This is used as an input feature in run-total and moneyline models.

    Args:
        home_wrc_vs_hand: Home lineup's platoon-adjusted wRC+ vs the away SP.
        away_wrc_vs_hand: Away lineup's platoon-adjusted wRC+ vs the home SP.

    Returns:
        Net matchup edge (home_wrc_vs_hand - away_wrc_vs_hand) as float.
    """
    edge = home_wrc_vs_hand - away_wrc_vs_hand
    logger.debug(
        "matchup_edge: home_wrc=%.1f away_wrc=%.1f edge=%.2f",
        home_wrc_vs_hand, away_wrc_vs_hand, edge,
    )
    return round(edge, 2)
