"""
Player-level and team-level platoon split features.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# League average wRC+ used when data is unavailable
LEAGUE_AVG_WRC = 100.0

# Default platoon advantage in wRC+ points when split data is unavailable
DEFAULT_PLATOON_SPLIT_DELTA = 12.0


def get_platoon_split(
    player_id: int | str,
    pitcher_hand: str,
    stats_df: pd.DataFrame,
) -> dict:
    """
    Return a player's platoon split statistics against a given pitcher handedness.

    Looks up:
        - wrc_plus_vs_L / wrc_plus_vs_R (preferred)
        - Falls back to overall wRC+ with a league-average platoon adjustment

    Args:
        player_id: Player identifier (int or str).
        pitcher_hand: Pitcher handedness ('L' or 'R').
        stats_df: DataFrame with columns:
            - player_id
            - hand (batter handedness: 'L', 'R', 'S')
            - wrc_plus (overall wRC+)
            - wrc_plus_vs_L (wRC+ vs LHP, optional)
            - wrc_plus_vs_R (wRC+ vs RHP, optional)
            - pa_vs_L (PA vs LHP, optional)
            - pa_vs_R (PA vs RHP, optional)

    Returns:
        Dict with keys:
            - player_id
            - pitcher_hand
            - wrc_plus_split (float): wRC+ in the relevant split
            - pa_split (int): plate appearances in the split (0 if unknown)
            - has_split_data (bool): True if actual split data was found
            - batter_hand (str): batter handedness
            - platoon_advantage (bool): True if batter has opposite-hand advantage
    """
    if pitcher_hand not in ("L", "R"):
        raise ValueError(f"pitcher_hand must be 'L' or 'R' (got '{pitcher_hand}')")

    result = {
        "player_id": player_id,
        "pitcher_hand": pitcher_hand,
        "wrc_plus_split": LEAGUE_AVG_WRC,
        "pa_split": 0,
        "has_split_data": False,
        "batter_hand": "R",
        "platoon_advantage": False,
    }

    if stats_df is None or stats_df.empty:
        logger.warning("get_platoon_split: empty stats_df for player %s", player_id)
        return result

    player_rows = stats_df[stats_df["player_id"] == player_id]
    if player_rows.empty:
        logger.debug("get_platoon_split: player %s not found in stats_df", player_id)
        return result

    row = player_rows.iloc[0]
    batter_hand = str(row.get("hand", "R") or "R")
    result["batter_hand"] = batter_hand

    # Determine platoon advantage
    if batter_hand == "S":
        result["platoon_advantage"] = True  # switch hitter always faces opposite hand
    else:
        result["platoon_advantage"] = batter_hand != pitcher_hand

    split_col = f"wrc_plus_vs_{pitcher_hand}"
    pa_col = f"pa_vs_{pitcher_hand}"

    if split_col in row.index and not pd.isna(row[split_col]):
        result["wrc_plus_split"] = float(row[split_col])
        result["pa_split"] = int(row.get(pa_col, 0) or 0)
        result["has_split_data"] = True
    else:
        # Fallback: overall wRC+ with platoon adjustment
        overall_wrc = float(row.get("wrc_plus", LEAGUE_AVG_WRC) or LEAGUE_AVG_WRC)
        if result["platoon_advantage"]:
            result["wrc_plus_split"] = overall_wrc + DEFAULT_PLATOON_SPLIT_DELTA / 2
        else:
            result["wrc_plus_split"] = overall_wrc - DEFAULT_PLATOON_SPLIT_DELTA / 2
        result["has_split_data"] = False

    logger.debug(
        "get_platoon_split: player=%s vs %s -> wrc=%.1f has_data=%s",
        player_id, pitcher_hand, result["wrc_plus_split"], result["has_split_data"],
    )
    return result


def team_platoon_advantage(
    lineup_df: pd.DataFrame,
    sp_hand: str,
    split_stats_df: pd.DataFrame,
) -> dict:
    """
    Compute team-level platoon advantage metrics for a lineup facing
    a specific starting pitcher hand.

    Args:
        lineup_df: DataFrame with columns:
            - player_id
            - batting_order (int, 1-9)
        sp_hand: Starting pitcher handedness ('L' or 'R').
        split_stats_df: DataFrame with per-player split stats (same schema
            as stats_df in get_platoon_split).

    Returns:
        Dict with keys:
            - team_wrc_vs_hand (float): Lineup's average platoon-adjusted wRC+
            - n_platoon_advantage (int): Batters with handedness advantage
            - n_total_batters (int): Total batters with data
            - pct_platoon_advantage (float): Fraction with advantage
            - data_coverage (float): Fraction of batters with split data
            - lineup_platoon_score (float): Composite score (wRC+ weighted)
    """
    if lineup_df is None or lineup_df.empty:
        return {
            "team_wrc_vs_hand": LEAGUE_AVG_WRC,
            "n_platoon_advantage": 0,
            "n_total_batters": 0,
            "pct_platoon_advantage": 0.0,
            "data_coverage": 0.0,
            "lineup_platoon_score": LEAGUE_AVG_WRC,
        }

    wrc_values: list[float] = []
    advantage_count = 0
    data_count = 0
    weights: list[float] = []

    for _, batter in lineup_df.iterrows():
        pid = batter.get("player_id")
        bo = int(batter.get("batting_order", 9) or 9)

        split = get_platoon_split(pid, sp_hand, split_stats_df)
        wrc_values.append(split["wrc_plus_split"])

        if split["platoon_advantage"]:
            advantage_count += 1
        if split["has_split_data"]:
            data_count += 1

        # Higher batting order positions see more PAs
        position_weight = max(1.3 - (bo - 1) * 0.05, 0.8)
        weights.append(position_weight)

    n = len(wrc_values)
    if n == 0:
        return {
            "team_wrc_vs_hand": LEAGUE_AVG_WRC,
            "n_platoon_advantage": 0,
            "n_total_batters": 0,
            "pct_platoon_advantage": 0.0,
            "data_coverage": 0.0,
            "lineup_platoon_score": LEAGUE_AVG_WRC,
        }

    team_wrc = float(np.average(wrc_values, weights=weights))
    pct_adv = advantage_count / n
    coverage = data_count / n

    # Composite platoon score: team wRC+ adjusted by coverage confidence
    # Lower coverage = regress toward league average
    lineup_platoon_score = team_wrc * coverage + LEAGUE_AVG_WRC * (1 - coverage)

    logger.debug(
        "team_platoon_advantage: sp=%s n=%d avg_wrc=%.1f pct_adv=%.2f coverage=%.2f",
        sp_hand, n, team_wrc, pct_adv, coverage,
    )

    return {
        "team_wrc_vs_hand": round(team_wrc, 2),
        "n_platoon_advantage": advantage_count,
        "n_total_batters": n,
        "pct_platoon_advantage": round(pct_adv, 4),
        "data_coverage": round(coverage, 4),
        "lineup_platoon_score": round(lineup_platoon_score, 2),
    }
