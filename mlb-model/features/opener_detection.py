"""
Opener detection: identifies when a starter is being used as an opener
(brief appearance before a bulk pitcher takes over) rather than a true
starting pitcher.

An opener is characterized by:
  - Recent starts averaging fewer than ip_threshold innings (default 2.0 IP)
  - A career profile more consistent with a reliever (< 50 career starts)
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Default innings-pitched threshold that separates openers from starters
DEFAULT_IP_THRESHOLD = 2.0

# Career starts threshold: pitchers with fewer than this are reliever-type
RELIEVER_TYPE_CAREER_STARTS = 50

# How many recent starts to use when computing recent avg IP
RECENT_STARTS_WINDOW = 5

# Confidence weighting: both signals contribute independently
RECENT_IP_WEIGHT = 0.60
CAREER_STARTS_WEIGHT = 0.40


def detect_opener(
    sp_id: int | str,
    pitch_log_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    ip_threshold: float = DEFAULT_IP_THRESHOLD,
) -> dict:
    """
    Detect whether a listed starting pitcher is being used as an opener.

    Two complementary signals are checked:
        1. Recent starts: average IP over the last RECENT_STARTS_WINDOW starts
           is below ip_threshold.
        2. Career profile: pitcher has fewer than RELIEVER_TYPE_CAREER_STARTS
           career starts (reliever-type arm).

    The opener_confidence score is a weighted sum of the two signal strengths,
    clamped to [0, 1].

    Args:
        sp_id: Starting pitcher identifier (matches player_id in both DataFrames).
        pitch_log_df: DataFrame of pitch-by-pitch or appearance logs with columns:
            - player_id (int/str)
            - game_date (date-like)
            - game_id (str/int)
            - innings_pitched (float): IP for that appearance
            - game_type (str): 'SP' for a starting appearance
        stats_df: DataFrame of pitcher season/career stats with columns:
            - player_id (int/str)
            - career_gs (int): Career games started
            - career_ip (float): Career innings pitched (optional)
        ip_threshold: IP per start below which the pitcher is flagged as opener.
            Defaults to 2.0 innings.

    Returns:
        Dict with keys:
            - is_opener (bool): True when opener detected.
            - opener_confidence (float): Confidence score in [0, 1].
            - expected_sp_innings (float): Predicted innings for this pitcher
              (recent avg IP, or 6.0 if data is absent and not an opener).
            - ci_widening_factor (float): 1.5 if opener detected, else 1.0.
              Applied to confidence-interval calculations downstream.
    """
    recent_avg_ip: Optional[float] = None
    career_gs: Optional[int] = None
    recent_signal_strength: float = 0.0
    career_signal_strength: float = 0.0

    # ------------------------------------------------------------------ #
    # Signal 1: Recent starts average IP                                    #
    # ------------------------------------------------------------------ #
    if pitch_log_df is not None and not pitch_log_df.empty:
        required_cols = {"player_id", "innings_pitched"}
        if required_cols.issubset(set(pitch_log_df.columns)):
            sp_logs = pitch_log_df[pitch_log_df["player_id"] == sp_id].copy()

            # Filter to starting appearances if game_type column exists
            if "game_type" in sp_logs.columns:
                sp_logs = sp_logs[sp_logs["game_type"] == "SP"]

            if not sp_logs.empty:
                # Sort by date descending and take recent window
                if "game_date" in sp_logs.columns:
                    sp_logs = sp_logs.sort_values("game_date", ascending=False)

                recent_starts = sp_logs.head(RECENT_STARTS_WINDOW)
                recent_avg_ip = float(recent_starts["innings_pitched"].mean())

                if recent_avg_ip < ip_threshold:
                    # Stronger signal the lower the IP (normalize against threshold)
                    recent_signal_strength = min(
                        1.0, (ip_threshold - recent_avg_ip) / ip_threshold
                    )
                    logger.debug(
                        "detect_opener: sp_id=%s recent_avg_ip=%.2f < threshold=%.2f "
                        "signal=%.3f",
                        sp_id, recent_avg_ip, ip_threshold, recent_signal_strength,
                    )
        else:
            logger.debug(
                "detect_opener: pitch_log_df missing columns %s",
                required_cols - set(pitch_log_df.columns),
            )

    # ------------------------------------------------------------------ #
    # Signal 2: Career starts (reliever-type profile)                       #
    # ------------------------------------------------------------------ #
    if stats_df is not None and not stats_df.empty:
        if "player_id" in stats_df.columns and "career_gs" in stats_df.columns:
            sp_stats = stats_df[stats_df["player_id"] == sp_id]
            if not sp_stats.empty:
                career_gs = int(sp_stats.iloc[0].get("career_gs", 0) or 0)
                if career_gs < RELIEVER_TYPE_CAREER_STARTS:
                    career_signal_strength = min(
                        1.0,
                        (RELIEVER_TYPE_CAREER_STARTS - career_gs)
                        / RELIEVER_TYPE_CAREER_STARTS,
                    )
                    logger.debug(
                        "detect_opener: sp_id=%s career_gs=%d < %d signal=%.3f",
                        sp_id, career_gs, RELIEVER_TYPE_CAREER_STARTS, career_signal_strength,
                    )

    # ------------------------------------------------------------------ #
    # Combine signals                                                        #
    # ------------------------------------------------------------------ #
    opener_confidence: float = (
        RECENT_IP_WEIGHT * recent_signal_strength
        + CAREER_STARTS_WEIGHT * career_signal_strength
    )
    opener_confidence = round(min(1.0, max(0.0, opener_confidence)), 4)

    # Threshold for calling it an opener: either strong recent signal or both
    # signals fire at moderate level
    is_opener: bool = (
        recent_signal_strength >= 0.5  # recent avg IP clearly below threshold
        or opener_confidence >= 0.5
    )

    # Expected innings: use recent average if available, else heuristic
    if recent_avg_ip is not None:
        expected_sp_innings: float = round(recent_avg_ip, 2)
    elif is_opener:
        expected_sp_innings = 1.0  # typical opener usage: ~1 inning
    else:
        expected_sp_innings = 6.0  # league-average starter

    ci_widening_factor: float = 1.5 if is_opener else 1.0

    result = {
        "is_opener": is_opener,
        "opener_confidence": opener_confidence,
        "expected_sp_innings": expected_sp_innings,
        "ci_widening_factor": ci_widening_factor,
    }

    logger.debug(
        "detect_opener: sp_id=%s is_opener=%s confidence=%.3f expected_ip=%.2f ci=%.1f",
        sp_id, is_opener, opener_confidence, expected_sp_innings, ci_widening_factor,
    )
    return result


def get_bulk_pitcher(
    game_id: int | str,
    lineups_df: pd.DataFrame,
) -> Optional[str | int]:
    """
    Identify the likely bulk pitcher for a game where an opener has been detected.

    The bulk pitcher is the second pitcher in the lineup order — when teams deploy
    an opener, the bulk arm is typically listed second in the expected pitching
    order column (if available) or is the first non-opener pitcher in the
    projected lineup.

    Args:
        game_id: Game identifier used to filter lineups_df.
        lineups_df: DataFrame of pitching lineup / projected usage with columns:
            - game_id (str/int)
            - player_id (int/str)
            - pitching_order (int): 1 = opener, 2 = bulk, 3+ = late relievers
            - is_starter (bool, optional): True for the listed starter
            - role (str, optional): 'opener', 'bulk', 'reliever'

    Returns:
        player_id of the projected bulk pitcher, or None if not identifiable.
    """
    if lineups_df is None or lineups_df.empty:
        logger.warning("get_bulk_pitcher: lineups_df is empty or None")
        return None

    if "game_id" not in lineups_df.columns:
        logger.warning("get_bulk_pitcher: lineups_df missing 'game_id' column")
        return None

    game_lineups = lineups_df[lineups_df["game_id"] == game_id]
    if game_lineups.empty:
        logger.debug("get_bulk_pitcher: no lineup rows for game_id=%s", game_id)
        return None

    # Prefer explicit 'bulk' role annotation
    if "role" in game_lineups.columns:
        bulk_rows = game_lineups[game_lineups["role"] == "bulk"]
        if not bulk_rows.empty:
            bulk_id = bulk_rows.iloc[0]["player_id"]
            logger.debug(
                "get_bulk_pitcher: found bulk pitcher via role column: %s", bulk_id
            )
            return bulk_id

    # Fall back to pitching_order == 2
    if "pitching_order" in game_lineups.columns:
        order2 = game_lineups[game_lineups["pitching_order"] == 2]
        if not order2.empty:
            bulk_id = order2.iloc[0]["player_id"]
            logger.debug(
                "get_bulk_pitcher: found bulk pitcher via pitching_order=2: %s", bulk_id
            )
            return bulk_id

    # Last resort: second row of lineup when sorted by pitching order
    sort_col = "pitching_order" if "pitching_order" in game_lineups.columns else None
    if sort_col:
        sorted_lineups = game_lineups.sort_values(sort_col)
    else:
        sorted_lineups = game_lineups

    if len(sorted_lineups) >= 2:
        bulk_id = sorted_lineups.iloc[1]["player_id"]
        logger.debug(
            "get_bulk_pitcher: bulk pitcher assumed as 2nd pitcher in lineup: %s", bulk_id
        )
        return bulk_id

    logger.debug("get_bulk_pitcher: unable to identify bulk pitcher for game_id=%s", game_id)
    return None
