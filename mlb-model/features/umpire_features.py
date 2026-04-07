"""
Umpire and crew historical feature extraction.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Neutral/fallback values
NEUTRAL_RUN_FACTOR = 1.0
NEUTRAL_K_BOOST = 0.0
NEUTRAL_OVER_RATE = 0.50
NEUTRAL_CHECK_SWING_RATE = 0.50
NEUTRAL_CONSISTENCY = 0.70


def get_ump_features(
    ump_name: str,
    umpires_df: pd.DataFrame,
    crews_df: pd.DataFrame,
) -> dict:
    """
    Extract run environment and call-quality features for a home plate umpire
    and their crew from historical data.

    Args:
        ump_name: Home plate umpire's name (must match umpires_df index/column).
        umpires_df: DataFrame with one row per umpire and columns:
            - ump_name (str): Umpire identifier (also usable as index).
            - run_environment_factor (float): Runs/game vs league avg (1.0 = neutral).
            - k_rate_delta (float): Change in K% relative to league avg (0.0 = neutral).
            - over_rate (float): Historical over-hit rate (fraction of games going over).
            - total_games (int): Sample size (games behind the plate).
        crews_df: DataFrame with crew-level aggregated stats (keyed by ump_name
            as crew chief or member):
            - ump_name (str): Any member of the crew.
            - crew_id (str/int): Crew identifier.
            - check_swing_call_rate (float): Fraction of check swings called strikes.
            - consistency_score (float): Strike zone consistency metric [0, 1].

    Returns:
        Dict with keys:
            - ump_run_environment_factor (float): Multiplicative run factor (1.0 = neutral)
            - ump_k_rate_boost (float): Additive K% change (positive = more Ks)
            - ump_over_hit_rate (float): Historical fraction of overs (0.50 = neutral)
            - crew_check_swing_call_rate (float): Check-swing called-strike rate
            - crew_consistency_score (float): Strike zone consistency [0, 1]
            - ump_sample_size (int): Number of games in umpire's history
            - ump_found (bool): Whether the umpire was found in the data
    """
    result = {
        "ump_run_environment_factor": NEUTRAL_RUN_FACTOR,
        "ump_k_rate_boost": NEUTRAL_K_BOOST,
        "ump_over_hit_rate": NEUTRAL_OVER_RATE,
        "crew_check_swing_call_rate": NEUTRAL_CHECK_SWING_RATE,
        "crew_consistency_score": NEUTRAL_CONSISTENCY,
        "ump_sample_size": 0,
        "ump_found": False,
    }

    if not ump_name or pd.isna(ump_name):
        logger.warning("get_ump_features: ump_name is empty/None, returning neutral values")
        return result

    # --- Umpire-level features ---
    if umpires_df is not None and not umpires_df.empty:
        ump_rows = umpires_df[umpires_df["ump_name"] == ump_name]
        if not ump_rows.empty:
            row = ump_rows.iloc[0]
            result["ump_run_environment_factor"] = float(
                row.get("run_environment_factor", NEUTRAL_RUN_FACTOR) or NEUTRAL_RUN_FACTOR
            )
            result["ump_k_rate_boost"] = float(
                row.get("k_rate_delta", NEUTRAL_K_BOOST) or NEUTRAL_K_BOOST
            )
            result["ump_over_hit_rate"] = float(
                row.get("over_rate", NEUTRAL_OVER_RATE) or NEUTRAL_OVER_RATE
            )
            result["ump_sample_size"] = int(row.get("total_games", 0) or 0)
            result["ump_found"] = True
        else:
            logger.debug("get_ump_features: umpire '%s' not found in umpires_df", ump_name)

    # --- Crew-level features ---
    if crews_df is not None and not crews_df.empty:
        crew_rows = crews_df[crews_df["ump_name"] == ump_name]
        if not crew_rows.empty:
            crew_row = crew_rows.iloc[0]
            result["crew_check_swing_call_rate"] = float(
                crew_row.get("check_swing_call_rate", NEUTRAL_CHECK_SWING_RATE)
                or NEUTRAL_CHECK_SWING_RATE
            )
            result["crew_consistency_score"] = float(
                crew_row.get("consistency_score", NEUTRAL_CONSISTENCY)
                or NEUTRAL_CONSISTENCY
            )
        else:
            logger.debug("get_ump_features: umpire '%s' not found in crews_df", ump_name)

    # Clamp values to sane ranges
    result["ump_run_environment_factor"] = max(0.5, min(1.5, result["ump_run_environment_factor"]))
    result["ump_k_rate_boost"] = max(-0.10, min(0.10, result["ump_k_rate_boost"]))
    result["ump_over_hit_rate"] = max(0.30, min(0.70, result["ump_over_hit_rate"]))
    result["crew_check_swing_call_rate"] = max(0.20, min(0.80, result["crew_check_swing_call_rate"]))
    result["crew_consistency_score"] = max(0.0, min(1.0, result["crew_consistency_score"]))

    logger.debug(
        "get_ump_features: ump=%s run_factor=%.3f k_boost=%.4f over_rate=%.3f found=%s",
        ump_name,
        result["ump_run_environment_factor"],
        result["ump_k_rate_boost"],
        result["ump_over_hit_rate"],
        result["ump_found"],
    )
    return result
