"""
Catcher framing run value features.
Framing runs quantify how many additional (or fewer) called strikes a catcher
generates relative to a league-average catcher, converted to runs.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Neutral / fallback values
NEUTRAL_FRAMING_RPG = 0.0
NEUTRAL_FRAMING_ADVANTAGE = 0.0

# A typical framing difference between an elite and poor framing catcher
# is roughly 20-25 runs per 120 games → ~0.17-0.21 runs/game
MAX_PLAUSIBLE_FRAMING_RPG = 0.30


def get_catcher_features(
    catcher_id: int | str,
    framing_df: pd.DataFrame,
) -> dict:
    """
    Return catcher framing run value features for use in pitcher metrics.

    Framing runs per game are used in effective_xfip() to adjust pitcher
    performance for the quality of framing support they receive.

    Args:
        catcher_id: Catcher's player identifier.
        framing_df: DataFrame with catcher framing data. Expected columns:
            - catcher_id (int/str): Player identifier.
            - framing_runs (float): Total framing runs above average (season).
            - games_caught (int): Games caught (for per-game normalization).
            - framing_runs_per_game (float, optional): Pre-computed per-game value.
            - framing_percentile (float, optional): Percentile rank [0, 100].

    Returns:
        Dict with keys:
            - framing_runs_per_game (float): Framing runs per game above average
              (negative = pitcher-friendly catcher, positive = pitcher-unfriendly;
               note: this convention matches effective_xfip's framing_adj sign)
            - framing_advantage_home (float): Same as framing_runs_per_game
              (named for clarity in build_features.py context)
            - framing_percentile (float): Percentile rank [0, 100]; 50 = average
            - catcher_found (bool): Whether catcher was found in framing_df
            - games_caught (int): Sample size (games caught)
    """
    result = {
        "framing_runs_per_game": NEUTRAL_FRAMING_RPG,
        "framing_advantage_home": NEUTRAL_FRAMING_ADVANTAGE,
        "framing_percentile": 50.0,
        "catcher_found": False,
        "games_caught": 0,
    }

    if catcher_id is None:
        logger.warning("get_catcher_features: catcher_id is None, returning neutral values")
        return result

    if framing_df is None or framing_df.empty:
        logger.warning(
            "get_catcher_features: framing_df is empty for catcher=%s", catcher_id
        )
        return result

    catcher_rows = framing_df[framing_df["catcher_id"] == catcher_id]
    if catcher_rows.empty:
        logger.debug(
            "get_catcher_features: catcher %s not found in framing_df", catcher_id
        )
        return result

    row = catcher_rows.iloc[0]

    # Prefer pre-computed per-game value
    if "framing_runs_per_game" in row.index and not pd.isna(row["framing_runs_per_game"]):
        framing_rpg = float(row["framing_runs_per_game"])
    else:
        framing_runs = float(row.get("framing_runs", 0.0) or 0.0)
        games = int(row.get("games_caught", 1) or 1)
        framing_rpg = framing_runs / max(games, 1)

    # Clamp to plausible range
    framing_rpg = max(-MAX_PLAUSIBLE_FRAMING_RPG, min(MAX_PLAUSIBLE_FRAMING_RPG, framing_rpg))

    games_caught = int(row.get("games_caught", 0) or 0)
    percentile = float(row.get("framing_percentile", 50.0) or 50.0)
    percentile = max(0.0, min(100.0, percentile))

    result.update(
        {
            "framing_runs_per_game": round(framing_rpg, 4),
            "framing_advantage_home": round(framing_rpg, 4),
            "framing_percentile": round(percentile, 1),
            "catcher_found": True,
            "games_caught": games_caught,
        }
    )

    logger.debug(
        "get_catcher_features: catcher=%s framing_rpg=%.4f percentile=%.1f games=%d",
        catcher_id, framing_rpg, percentile, games_caught,
    )
    return result
