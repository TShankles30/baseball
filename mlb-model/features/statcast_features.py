"""
Statcast feature engineering: xwOBA, barrel rate, whiff rate, chase rate,
hard hit rate, BABIP luck, and LOB% luck adjustments.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# League-average constants (2023-2025 era)
LEAGUE_AVG_XWOBA = 0.318
LEAGUE_AVG_BARREL_RATE = 0.082
LEAGUE_AVG_WHIFF_RATE = 0.245
LEAGUE_AVG_CHASE_RATE = 0.290
LEAGUE_AVG_HARD_HIT_RATE = 0.370
LEAGUE_AVG_BABIP = 0.298
LEAGUE_AVG_LOB_PCT = 0.720


def compute_statcast_features(
    statcast_df: pd.DataFrame,
    team: str,
    hand_split: Optional[str] = None,
) -> dict:
    """
    Compute Statcast-derived offensive and pitching quality metrics for a team.

    Aggregates pitch-level or batted-ball-level Statcast data into game-level
    features. Can be filtered by pitcher/batter handedness for split analysis.

    Args:
        statcast_df: DataFrame with Statcast event-level data. Expected columns
            (all optional; function degrades gracefully if missing):
            - team (str): Batting or pitching team abbreviation
            - estimated_woba_using_speedangle (float): xwOBA per event
            - barrel (int/bool): Barrel indicator (1 = barrel)
            - swing_miss (int/bool): Swinging strike indicator
            - swing (int/bool): Swing indicator (for whiff rate denominator)
            - out_of_zone (int/bool): Pitch outside zone indicator
            - chase (int/bool): Chase (swing at out-of-zone pitch)
            - launch_speed (float): Exit velocity (mph)
            - babip (float, optional): BABIP per event (or computed)
            - pitcher_hand (str, optional): 'L' or 'R' for split filtering
        team: Team abbreviation to filter on.
        hand_split: Optional pitcher/batter hand to filter ('L', 'R', or None).

    Returns:
        Dict with keys:
            - xwoba (float): Team's average xwOBA
            - barrel_rate (float): Barrels per batted ball event
            - whiff_rate (float): Swinging strikes per swing
            - chase_rate (float): Chase rate (swings at out-of-zone / out-of-zone pitches)
            - hard_hit_rate (float): Fraction of BBE with exit velo >= 95 mph
            - babip (float): Observed BABIP
            - n_events (int): Number of events in sample
            - has_data (bool): Whether sufficient data was found
    """
    neutral = {
        "xwoba": LEAGUE_AVG_XWOBA,
        "barrel_rate": LEAGUE_AVG_BARREL_RATE,
        "whiff_rate": LEAGUE_AVG_WHIFF_RATE,
        "chase_rate": LEAGUE_AVG_CHASE_RATE,
        "hard_hit_rate": LEAGUE_AVG_HARD_HIT_RATE,
        "babip": LEAGUE_AVG_BABIP,
        "n_events": 0,
        "has_data": False,
    }

    if statcast_df is None or statcast_df.empty:
        logger.warning("compute_statcast_features: empty statcast_df for team=%s", team)
        return neutral

    df = statcast_df.copy()

    # Filter to team
    if "team" in df.columns:
        df = df[df["team"] == team]

    # Filter by hand split if requested
    if hand_split and "pitcher_hand" in df.columns:
        df = df[df["pitcher_hand"] == hand_split]

    if df.empty:
        logger.debug(
            "compute_statcast_features: no data for team=%s hand=%s", team, hand_split
        )
        return neutral

    n_events = len(df)
    result = neutral.copy()
    result["n_events"] = n_events
    result["has_data"] = n_events > 0

    # xwOBA
    xwoba_col = "estimated_woba_using_speedangle"
    if xwoba_col in df.columns:
        vals = df[xwoba_col].dropna()
        if not vals.empty:
            result["xwoba"] = round(float(vals.mean()), 4)

    # Barrel rate (barrels / batted ball events)
    if "barrel" in df.columns:
        barrels = int(df["barrel"].sum())
        bbe = n_events  # treat all events as BBE (caller should pre-filter)
        result["barrel_rate"] = round(barrels / max(bbe, 1), 4)

    # Whiff rate (swinging strikes / swings)
    if "swing_miss" in df.columns and "swing" in df.columns:
        swings = int(df["swing"].sum())
        misses = int(df["swing_miss"].sum())
        result["whiff_rate"] = round(misses / max(swings, 1), 4)

    # Chase rate (swings at out-of-zone / out-of-zone pitches)
    if "chase" in df.columns and "out_of_zone" in df.columns:
        ooz = int(df["out_of_zone"].sum())
        chases = int(df["chase"].sum())
        result["chase_rate"] = round(chases / max(ooz, 1), 4)

    # Hard hit rate (exit velo >= 95 mph)
    if "launch_speed" in df.columns:
        ev = df["launch_speed"].dropna()
        if not ev.empty:
            result["hard_hit_rate"] = round(float((ev >= 95.0).mean()), 4)

    # BABIP
    if "babip" in df.columns:
        babip_vals = df["babip"].dropna()
        if not babip_vals.empty:
            result["babip"] = round(float(babip_vals.mean()), 4)

    logger.debug(
        "compute_statcast_features: team=%s hand=%s n=%d xwoba=%.3f barrel=%.3f",
        team, hand_split, n_events, result["xwoba"], result["barrel_rate"],
    )
    return result


def compute_luck_adjustment(
    babip: float,
    xbabip: float,
    lob_pct: float,
    xlob_pct: float,
) -> dict:
    """
    Compute luck-driven performance adjustments for BABIP and LOB%.

    A team with BABIP > xBABIP has been getting "lucky" on balls in play
    and is expected to regress. Similarly for LOB%.

    Args:
        babip: Observed BABIP (e.g., 0.315).
        xbabip: Expected BABIP from Statcast metrics (e.g., 0.298).
        lob_pct: Observed left-on-base percentage (e.g., 0.74).
        xlob_pct: Expected LOB% (e.g., 0.72).

    Returns:
        Dict with keys:
            - babip_luck (float): Positive = lucky (BABIP > xBABIP), negative = unlucky
            - lob_luck (float): Positive = lucky (LOB% > xLOB%), negative = unlucky
            - combined_luck_score (float): Weighted luck composite (positive = lucky team)
            - run_rate_overperformance (float): Estimated runs/game over/under-performance
              due to luck (positive = team scoring more than expected from true talent)
    """
    babip_luck = babip - xbabip
    lob_luck = lob_pct - xlob_pct

    # A +0.01 BABIP luck ≈ +0.15 R/G for a typical offense
    # A +0.01 LOB% luck ≈ -0.08 R/G (higher LOB% = fewer runs scoring)
    BABIP_LUCK_SCALE = 15.0   # runs/game per unit of BABIP luck
    LOB_LUCK_SCALE = -8.0     # runs/game per unit of LOB% luck

    run_overperformance = (
        babip_luck * BABIP_LUCK_SCALE
        + lob_luck * LOB_LUCK_SCALE
    )

    # Combined luck score (positive = team has been benefiting from luck)
    # Weighted 60% BABIP, 40% LOB%
    combined = 0.60 * babip_luck / 0.020 + 0.40 * lob_luck / 0.015
    # Normalize to rough [-1, 1] scale (divide by typical max)
    combined = max(-3.0, min(3.0, combined))

    logger.debug(
        "compute_luck_adjustment: babip_luck=%.4f lob_luck=%.4f combined=%.3f run_over=%.3f",
        babip_luck, lob_luck, combined, run_overperformance,
    )

    return {
        "babip_luck": round(babip_luck, 4),
        "lob_luck": round(lob_luck, 4),
        "combined_luck_score": round(combined, 4),
        "run_rate_overperformance": round(run_overperformance, 4),
    }
