"""
Era segmentation features and recency-based sample weights.

Separates seasons into pre-/post-rule-change eras and the 2021/2022
dead-ball era for appropriate sample weighting.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Union

import pandas as pd

from config import (
    POST_RULE_CHANGE_SEASONS,
    PRE_RULE_CHANGE_SEASONS,
    RECENCY_WEIGHT_POST,
    RECENCY_WEIGHT_PRE,
    SEPTEMBER_RELIABILITY_DISCOUNT,
)

logger = logging.getLogger(__name__)

# Seasons with the reduced-carry baseball (lower HR environment)
DEAD_BALL_2021 = 2021
DEAD_BALL_2022 = 2022

# September roster expansion cutoff (month number)
SEPTEMBER_MONTH = 9


def get_era_features(season: int) -> dict:
    """
    Return era classification flags for a given season.

    The 2023+ seasons saw significant rule changes:
    - Pitch clock (reduces pace-of-play, slightly more contact)
    - Larger bases (more SB attempts)
    - Shift restrictions (more hits, especially pull hitters)

    The 2021 season used a dead ball (reduced carry) that suppressed HR rates,
    followed by a partial reversion in 2022.

    Args:
        season: MLB season year (e.g., 2023).

    Returns:
        Dict with keys:
            - is_post_rule_change (bool): Season is in POST_RULE_CHANGE_SEASONS
            - is_pre_rule_change (bool): Season is in PRE_RULE_CHANGE_SEASONS
            - is_2021_dead_ball (bool): Season is 2021
            - is_2022_dead_ball (bool): Season is 2022
            - era_label (str): Human-readable era label
            - sample_weight_base (float): Base weight before date-level adjustment
    """
    is_post = season in POST_RULE_CHANGE_SEASONS
    is_pre = season in PRE_RULE_CHANGE_SEASONS
    is_2021 = season == DEAD_BALL_2021
    is_2022 = season == DEAD_BALL_2022

    if is_post:
        era_label = "post_rule_change"
        base_weight = RECENCY_WEIGHT_POST
    elif is_2021:
        era_label = "dead_ball_2021"
        base_weight = RECENCY_WEIGHT_PRE * 0.75  # down-weight heavily
    elif is_2022:
        era_label = "dead_ball_2022"
        base_weight = RECENCY_WEIGHT_PRE * 0.85
    elif is_pre:
        era_label = "pre_rule_change"
        base_weight = RECENCY_WEIGHT_PRE
    else:
        # Unknown / unsupported season (e.g., 2020 shortened, pre-2019)
        era_label = "other"
        base_weight = RECENCY_WEIGHT_PRE * 0.50

    logger.debug(
        "get_era_features: season=%d era=%s weight=%.2f", season, era_label, base_weight
    )

    return {
        "is_post_rule_change": is_post,
        "is_pre_rule_change": is_pre,
        "is_2021_dead_ball": is_2021,
        "is_2022_dead_ball": is_2022,
        "era_label": era_label,
        "sample_weight_base": base_weight,
    }


def get_sample_weight(
    season: int,
    game_date: Union[str, date, datetime, pd.Timestamp],
) -> float:
    """
    Compute a recency-weighted sample weight for a single game observation.

    Rules:
    1. Start from the era base weight (RECENCY_WEIGHT_POST or RECENCY_WEIGHT_PRE).
    2. Apply a September reliability discount (roster expansion creates noise).
    3. Post-rule-change seasons receive a linear within-season recency boost:
       games later in the season are weighted slightly higher (max +20%).

    Args:
        season: MLB season year.
        game_date: Date of the game.

    Returns:
        Sample weight (float, > 0). Higher = more influential in model training.
    """
    era = get_era_features(season)
    weight = era["sample_weight_base"]

    # Parse game_date
    if isinstance(game_date, str):
        game_date_ts = pd.Timestamp(game_date)
    elif isinstance(game_date, pd.Timestamp):
        game_date_ts = game_date
    else:
        game_date_ts = pd.Timestamp(game_date)

    month = game_date_ts.month

    # September discount: roster chaos, September call-ups, etc.
    if month >= SEPTEMBER_MONTH:
        weight *= SEPTEMBER_RELIABILITY_DISCOUNT
        logger.debug(
            "get_sample_weight: september discount applied (season=%d date=%s)",
            season, game_date,
        )

    # Within-season recency boost for post-rule-change seasons
    # Scale by day-of-year: range ~60 (April) to ~285 (October)
    if era["is_post_rule_change"]:
        doy = game_date_ts.day_of_year
        # Normalize to [0, 1] over the MLB season (day 80 to day 285)
        SEASON_START_DOY = 80
        SEASON_END_DOY = 285
        normalized = (doy - SEASON_START_DOY) / max(SEASON_END_DOY - SEASON_START_DOY, 1)
        normalized = max(0.0, min(1.0, normalized))
        # Boost up to 20% for games later in the season
        recency_boost = 1.0 + 0.20 * normalized
        weight *= recency_boost

    logger.debug(
        "get_sample_weight: season=%d date=%s weight=%.4f",
        season, game_date, weight,
    )
    return round(weight, 4)
