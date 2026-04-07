"""
Pitcher metric feature engineering: effective xFIP, K-BB%, WHIP,
GB rate, stress index, and fatigue multiplier.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Effective xFIP
# ---------------------------------------------------------------------------

def effective_xfip(
    raw_xfip: float,
    framing_runs_pg: float,
    park_run_factor: float,
) -> float:
    """
    Adjust raw xFIP for catcher framing and park factor to produce a
    context-adjusted ERA estimator.

    Framing adjustment:
        Negative framing_runs_pg (catcher helps pitcher) lowers the effective
        xFIP. Positive framing_runs_pg (catcher hurts pitcher) raises it.
        One framing run per game ≈ 0.09 xFIP points (9 runs / 9 innings).

    Park adjustment:
        Pitching in a hitter-friendly park (park_run_factor > 1.0) inflates
        ERA; we divide by park_run_factor to get a park-neutral estimate, then
        re-multiply by 1.0 so the output is always in ERA-scale but park-
        neutralized. In the model pipeline the park factor is re-applied during
        run-total projection; here we just park-neutralize the pitcher number.

    Args:
        raw_xfip: Pitcher's xFIP from FanGraphs or equivalent.
        framing_runs_pg: Catcher framing runs per game (negative = pitcher-
                         friendly catcher, positive = pitcher-unfriendly).
        park_run_factor: Multiplicative park run factor (1.0 = neutral).

    Returns:
        Park-neutral, framing-adjusted xFIP (float).

    Raises:
        ValueError: If park_run_factor <= 0.
    """
    if park_run_factor <= 0:
        raise ValueError(f"park_run_factor must be positive (got {park_run_factor})")

    # Framing adjustment: ~0.09 xFIP per framing run/game
    FRAMING_SCALE = 0.09
    framing_adj = framing_runs_pg * FRAMING_SCALE

    # Park neutralization
    park_adj_xfip = raw_xfip / park_run_factor

    eff = park_adj_xfip + framing_adj

    logger.debug(
        "effective_xfip: raw=%.3f framing_adj=%.3f park_factor=%.3f -> eff=%.3f",
        raw_xfip, framing_adj, park_run_factor, eff,
    )
    return round(eff, 4)


# ---------------------------------------------------------------------------
# K-BB%
# ---------------------------------------------------------------------------

def k_bb_pct(strikeouts: float, walks: float, batters_faced: float) -> float:
    """
    Compute K-BB% (strikeout rate minus walk rate) as a control/stuff proxy.

    Args:
        strikeouts: Number of strikeouts.
        walks: Number of walks (BB, excluding IBB optional).
        batters_faced: Total batters faced.

    Returns:
        K-BB% as a decimal (e.g., 0.15 = 15%).

    Raises:
        ValueError: If batters_faced <= 0.
    """
    if batters_faced <= 0:
        raise ValueError(f"batters_faced must be positive (got {batters_faced})")
    return (strikeouts - walks) / batters_faced


# ---------------------------------------------------------------------------
# WHIP
# ---------------------------------------------------------------------------

def whip(walks: float, hits: float, innings_pitched: float) -> float:
    """
    Compute WHIP (walks + hits per inning pitched).

    Args:
        walks: Number of walks allowed.
        hits: Number of hits allowed.
        innings_pitched: Innings pitched (fractional innings as decimals).

    Returns:
        WHIP (float).

    Raises:
        ValueError: If innings_pitched <= 0.
    """
    if innings_pitched <= 0:
        raise ValueError(f"innings_pitched must be positive (got {innings_pitched})")
    return (walks + hits) / innings_pitched


# ---------------------------------------------------------------------------
# GB Rate
# ---------------------------------------------------------------------------

def gb_rate(ground_balls: float, fly_balls: float, line_drives: float = 0.0) -> float:
    """
    Compute ground ball rate as a fraction of balls in play.

    Args:
        ground_balls: Number of ground balls.
        fly_balls: Number of fly balls (including pop-ups).
        line_drives: Number of line drives (default 0 if not available).

    Returns:
        GB rate as a decimal in [0, 1].

    Raises:
        ValueError: If total balls in play is zero.
    """
    total = ground_balls + fly_balls + line_drives
    if total <= 0:
        raise ValueError(
            f"Total batted balls must be positive "
            f"(GB={ground_balls}, FB={fly_balls}, LD={line_drives})"
        )
    return ground_balls / total


# ---------------------------------------------------------------------------
# Stress Index
# ---------------------------------------------------------------------------

def stress_index(pitch_log_df: pd.DataFrame) -> float:
    """
    Compute a pitcher's stress index from their most recent start.

    Stress index = (pitches thrown in high-leverage situations) /
                   (total pitches in last start)

    High-leverage is defined as leverage_index >= 1.5 (Fangraphs scale).

    Args:
        pitch_log_df: DataFrame with columns:
            - pitcher_id (int/str)
            - game_date (datetime-like or str)
            - pitch_number (int)
            - leverage_index (float)
            - game_type (str): 'SP' rows for this pitcher's starts

    Returns:
        Stress index in [0, 1]. Returns 0.0 if pitch_log_df is empty or
        leverage_index column is missing.
    """
    if pitch_log_df is None or pitch_log_df.empty:
        logger.warning("stress_index: empty pitch_log_df, returning 0.0")
        return 0.0

    required = {"leverage_index", "pitch_number"}
    missing = required - set(pitch_log_df.columns)
    if missing:
        logger.warning("stress_index: missing columns %s, returning 0.0", missing)
        return 0.0

    total_pitches = len(pitch_log_df)
    if total_pitches == 0:
        return 0.0

    HIGH_LI_THRESHOLD = 1.5
    high_li_pitches = (pitch_log_df["leverage_index"] >= HIGH_LI_THRESHOLD).sum()

    idx = high_li_pitches / total_pitches
    logger.debug(
        "stress_index: %d high-LI pitches / %d total = %.4f",
        high_li_pitches, total_pitches, idx,
    )
    return round(float(idx), 4)


# ---------------------------------------------------------------------------
# Fatigue Multiplier
# ---------------------------------------------------------------------------

def fatigue_multiplier(days_rest: int, last_start_pitches: int) -> float:
    """
    Compute a fatigue multiplier that scales pitcher performance degradation.

    Rules:
        - Normal rest (5+ days): multiplier = 1.0 (no fatigue adjustment)
        - Short rest (4 days): multiplier = 1.08 (8% performance degradation)
        - Very short rest (3 days): multiplier = 1.18
        - Extended rest (7+ days): multiplier = 1.04 (rust adjustment)
        - High pitch count in last start (> 100 pitches): additional +0.04
        - Very high pitch count (> 115 pitches): additional +0.06 (cumulative)

    A multiplier > 1.0 means the pitcher's ERA/xFIP is expected to be higher
    (worse) than baseline due to fatigue or rust.

    Args:
        days_rest: Days since last start (integer).
        last_start_pitches: Number of pitches thrown in most recent start.

    Returns:
        Fatigue multiplier >= 1.0 (float).
    """
    if days_rest < 0:
        logger.warning("fatigue_multiplier: negative days_rest=%d, clamping to 0", days_rest)
        days_rest = 0

    # Base rest adjustment
    if days_rest <= 2:
        base = 1.25  # very short rest / bullpen emergency
    elif days_rest == 3:
        base = 1.18
    elif days_rest == 4:
        base = 1.08
    elif days_rest in (5, 6):
        base = 1.00
    elif days_rest == 7:
        base = 1.02
    else:  # 8+ days
        base = 1.04

    # Pitch count adjustment on top of base
    pitch_adj = 0.0
    if last_start_pitches > 115:
        pitch_adj = 0.06
    elif last_start_pitches > 100:
        pitch_adj = 0.04

    multiplier = base + pitch_adj

    logger.debug(
        "fatigue_multiplier: days_rest=%d pitches=%d -> base=%.2f pitch_adj=%.2f mult=%.4f",
        days_rest, last_start_pitches, base, pitch_adj, multiplier,
    )
    return round(multiplier, 4)
