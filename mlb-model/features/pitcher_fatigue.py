"""
Pitcher fatigue feature computation from recent pitch log usage.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from features.pitcher_metrics import fatigue_multiplier as _fatigue_multiplier
from features.pitcher_metrics import stress_index as _stress_index

logger = logging.getLogger(__name__)


def compute_fatigue_features(
    pitch_log_df: pd.DataFrame,
    pitcher_id: int | str,
    game_date: str | pd.Timestamp,
) -> dict:
    """
    Compute pitcher fatigue features from recent pitch log data.

    Looks at the pitcher's most recent start (SP appearance) before game_date
    and computes:
    - Last start pitches and date
    - Days of rest since last start
    - Stress index of last start (high-leverage pitch fraction)
    - Fatigue multiplier (performance degradation estimate)

    Args:
        pitch_log_df: DataFrame with columns:
            - pitcher_id (int/str)
            - game_date (date/datetime-like)
            - role (str): 'SP', 'RP', 'CL'
            - pitches (int): total pitches in appearance
            - leverage_index (float, optional): per-pitch LI
            - pitch_number (int, optional): within-game pitch sequence
        pitcher_id: The starting pitcher's identifier.
        game_date: Date of the upcoming game.

    Returns:
        Dict with keys:
            - last_start_pitches (int): Pitches in most recent start (0 if none)
            - last_start_date (str | None): ISO date of last start, or None
            - days_rest (int): Days since last start (99 if no prior start)
            - stress_index_last (float): High-LI pitch fraction in last start
            - fatigue_multiplier (float): Performance multiplier (1.0 = no fatigue)
            - has_prior_start (bool): Whether a prior start was found
    """
    result = {
        "last_start_pitches": 0,
        "last_start_date": None,
        "days_rest": 99,
        "stress_index_last": 0.0,
        "fatigue_multiplier": 1.0,
        "has_prior_start": False,
    }

    if pitch_log_df is None or pitch_log_df.empty:
        logger.warning(
            "compute_fatigue_features: empty pitch_log_df for pitcher=%s", pitcher_id
        )
        return result

    game_date_ts = pd.Timestamp(game_date)
    df = pitch_log_df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])

    # Filter to this pitcher's starts prior to game_date
    pitcher_starts = df[
        (df["pitcher_id"] == pitcher_id)
        & (df["role"] == "SP")
        & (df["game_date"] < game_date_ts)
    ].copy()

    if pitcher_starts.empty:
        logger.debug(
            "compute_fatigue_features: no prior starts for pitcher=%s before %s",
            pitcher_id, game_date,
        )
        return result

    # Get the most recent start
    last_start = pitcher_starts.loc[pitcher_starts["game_date"].idxmax()]
    last_date = pd.Timestamp(last_start["game_date"])

    days_rest = (game_date_ts - last_date).days
    last_pitches = int(last_start.get("pitches", 0) or 0)

    result["last_start_date"] = last_date.date().isoformat()
    result["last_start_pitches"] = last_pitches
    result["days_rest"] = days_rest
    result["has_prior_start"] = True

    # Compute stress index from pitch-level data of that start
    # If pitch_log_df has per-pitch rows (with pitch_number), use them
    last_start_pitches_df = pitcher_starts[
        pitcher_starts["game_date"] == last_date
    ].copy()

    # Determine if the log is pitch-level (many rows per game) or game-level (1 row)
    is_pitch_level = (
        "pitch_number" in last_start_pitches_df.columns
        and len(last_start_pitches_df) > 1
    )

    if is_pitch_level and "leverage_index" in last_start_pitches_df.columns:
        si = _stress_index(last_start_pitches_df)
    elif "leverage_index" in last_start.index and pd.notna(last_start.get("leverage_index")):
        # Aggregated: treat single-row LI as stress proxy
        li = float(last_start["leverage_index"])
        si = min(li / 3.0, 1.0)  # normalize: LI=3 → 100% stress
    else:
        si = 0.0

    result["stress_index_last"] = round(si, 4)

    # Fatigue multiplier
    mult = _fatigue_multiplier(days_rest, last_pitches)
    result["fatigue_multiplier"] = mult

    logger.debug(
        "compute_fatigue_features: pitcher=%s last_start=%s days_rest=%d "
        "pitches=%d stress=%.3f fatigue_mult=%.3f",
        pitcher_id, result["last_start_date"], days_rest,
        last_pitches, si, mult,
    )
    return result
