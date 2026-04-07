"""
Bullpen availability matrix based on recent pitch logs.
Computes effective bullpen xFIP, depth score, closer availability,
warning flags, and doubleheader-specific depletion for game 2.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from config import DH_INNINGS

logger = logging.getLogger(__name__)

# Rolling window for recent bullpen usage
BULLPEN_ROLLING_DAYS = 3

# Pitch count thresholds for availability classification
UNAVAILABLE_PITCHES_1D = 30      # threw 30+ pitches yesterday → unavailable today
UNAVAILABLE_PITCHES_2D = 50      # threw 50+ pitches in either of last 2 days → unavailable
TIRED_PITCHES_1D = 20            # 20-29 pitches yesterday → "tired" (partial availability)
CLOSER_ROLE_IP_MIN = 0.2         # minimum IP in an appearance to count

# Fallback xFIP for bullpen when data is sparse
FALLBACK_BULLPEN_XFIP = 4.40
FALLBACK_DEPTH_SCORE = 0.50


def _days_since(game_date: pd.Timestamp, appearance_date: pd.Timestamp) -> int:
    """Return integer days between appearance_date and game_date."""
    return (game_date - appearance_date).days


def compute_bullpen_availability(
    pitch_log_df: pd.DataFrame,
    team: str,
    game_date: str | pd.Timestamp,
) -> dict:
    """
    Build a bullpen availability profile from recent pitch logs.

    The function computes:
    - Which relievers are available (based on recent pitch counts and rest)
    - Effective bullpen xFIP from available arms (PA-weighted average)
    - Depth score (fraction of top-8 relievers available)
    - Closer availability flag
    - Bullpen warning flag (depth critically depleted)
    - Game 2 DH depletion estimate (if game 1 of DH occurred same day)

    Args:
        pitch_log_df: DataFrame with columns:
            - pitcher_id (int/str)
            - team (str)
            - game_date (date/datetime-like)
            - pitches (int): pitches thrown in appearance
            - ip (float): innings pitched in appearance
            - is_closer (bool): whether this pitcher is the team's closer
            - xfip (float): pitcher's rolling xFIP
            - role (str): 'SP', 'RP', 'CL'
        team: Team abbreviation (e.g., 'NYY', 'LAD').
        game_date: The date of the game being evaluated.

    Returns:
        Dict with keys:
            - effective_bullpen_xfip (float): PA-weighted xFIP of available relievers
            - bullpen_depth_score (float): Fraction of top-8 relievers available [0,1]
            - closer_available (bool): True if team's closer is available
            - bullpen_warning (bool): True if fewer than 4 relievers available
            - game2_bullpen_depletion (float): Depletion score for DH game 2 [0,1]
            - n_available (int): Count of available relievers
            - n_unavailable (int): Count of unavailable relievers
    """
    result = {
        "effective_bullpen_xfip": FALLBACK_BULLPEN_XFIP,
        "bullpen_depth_score": FALLBACK_DEPTH_SCORE,
        "closer_available": True,
        "bullpen_warning": False,
        "game2_bullpen_depletion": 0.0,
        "n_available": 0,
        "n_unavailable": 0,
    }

    if pitch_log_df is None or pitch_log_df.empty:
        logger.warning(
            "compute_bullpen_availability: empty pitch_log_df for team=%s", team
        )
        return result

    game_date_ts = pd.Timestamp(game_date)
    cutoff_date = game_date_ts - pd.Timedelta(days=BULLPEN_ROLLING_DAYS)

    # Filter to this team's relievers in the rolling window (before game_date)
    df = pitch_log_df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])

    team_rp = df[
        (df["team"] == team)
        & (df["role"].isin(["RP", "CL"]))
        & (df["game_date"] >= cutoff_date)
        & (df["game_date"] < game_date_ts)
    ].copy()

    # Aggregate per pitcher: total pitches per day
    if team_rp.empty:
        logger.debug(
            "compute_bullpen_availability: no recent RP appearances for team=%s", team
        )
        return result

    team_rp["days_ago"] = team_rp["game_date"].apply(
        lambda d: _days_since(game_date_ts, d)
    )

    # Get unique relievers and their status
    pitcher_ids = team_rp["pitcher_id"].unique()
    available_relievers: list[dict] = []
    unavailable_count = 0

    for pid in pitcher_ids:
        p_log = team_rp[team_rp["pitcher_id"] == pid]

        # Pitches in each of the last 3 days
        pitches_1d = int(
            p_log[p_log["days_ago"] == 1]["pitches"].sum()
        )
        pitches_2d = int(
            p_log[p_log["days_ago"] == 2]["pitches"].sum()
        )

        is_cl = bool(p_log["is_closer"].any()) if "is_closer" in p_log.columns else False
        pitcher_xfip = float(
            p_log["xfip"].dropna().mean() if "xfip" in p_log.columns else FALLBACK_BULLPEN_XFIP
        ) or FALLBACK_BULLPEN_XFIP

        # Availability logic
        unavailable = (
            pitches_1d >= UNAVAILABLE_PITCHES_1D
            or pitches_2d >= UNAVAILABLE_PITCHES_2D
        )
        tired = (
            not unavailable
            and pitches_1d >= TIRED_PITCHES_1D
        )

        if unavailable:
            unavailable_count += 1
            if is_cl:
                result["closer_available"] = False
        else:
            available_relievers.append(
                {
                    "pitcher_id": pid,
                    "xfip": pitcher_xfip,
                    "is_closer": is_cl,
                    "tired": tired,
                    # Partial weight for tired arms
                    "availability_weight": 0.60 if tired else 1.0,
                }
            )

    n_available = len(available_relievers)
    result["n_available"] = n_available
    result["n_unavailable"] = unavailable_count

    if n_available == 0:
        result["bullpen_warning"] = True
        return result

    # Effective xFIP: weighted average of available arms, tiredness-adjusted
    xfip_vals = np.array([r["xfip"] for r in available_relievers])
    weights = np.array([r["availability_weight"] for r in available_relievers])
    eff_xfip = float(np.average(xfip_vals, weights=weights))
    # Tired arms get a penalty
    tired_fraction = sum(1 for r in available_relievers if r["tired"]) / n_available
    eff_xfip += tired_fraction * 0.15  # 0.15 ERA points for a tired bullpen

    result["effective_bullpen_xfip"] = round(eff_xfip, 3)

    # Depth score: top 8 available model assumes 8-man bullpen
    BULLPEN_FULL_DEPTH = 8
    depth_score = min(n_available / BULLPEN_FULL_DEPTH, 1.0)
    result["bullpen_depth_score"] = round(depth_score, 3)

    # Warning: fewer than 4 arms available
    result["bullpen_warning"] = n_available < 4

    # Game 2 DH depletion: estimate additional depletion from game 1 same day
    # Game 1 pitchers who appear in pitch_log for game_date itself
    game1_usage = df[
        (df["team"] == team)
        & (df["role"].isin(["RP", "CL"]))
        & (df["game_date"] == game_date_ts)
    ]
    if not game1_usage.empty:
        game1_pitches = game1_usage["pitches"].sum()
        # Each 15 pitches used in game 1 represents ~1 arm depleted
        arms_depleted_g1 = min(game1_pitches / 15.0 / BULLPEN_FULL_DEPTH, 1.0)
        result["game2_bullpen_depletion"] = round(float(arms_depleted_g1), 3)
    else:
        result["game2_bullpen_depletion"] = 0.0

    logger.debug(
        "compute_bullpen_availability: team=%s date=%s available=%d unavailable=%d "
        "eff_xfip=%.2f depth=%.2f closer=%s warning=%s",
        team, game_date, n_available, unavailable_count,
        result["effective_bullpen_xfip"], result["bullpen_depth_score"],
        result["closer_available"], result["bullpen_warning"],
    )
    return result
