"""
Park factor feature extraction from historical park factor data.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Thresholds for labeling parks
HITTERS_PARK_THRESHOLD = 1.05   # park_run_factor > this → hitter's park
PITCHERS_PARK_THRESHOLD = 0.95  # park_run_factor < this → pitcher's park

# Coors Field venue identifiers
COORS_VENUES = {"coors field", "coors", "lkc"}  # LKC = legacy key

# Neutral defaults
NEUTRAL_RUN_FACTOR = 1.0
NEUTRAL_HR_FACTOR = 1.0
NEUTRAL_HITS_FACTOR = 1.0


def get_park_features(
    venue: str,
    park_factors_df: pd.DataFrame,
) -> dict:
    """
    Extract park-level run environment factors for a given venue.

    Args:
        venue: Stadium/venue name (must match park_factors_df['venue']).
        park_factors_df: DataFrame with one row per venue and columns:
            - venue (str): Venue name.
            - park_run_factor (float): Overall run factor (1.0 = neutral).
            - park_hr_factor (float): HR-specific factor (1.0 = neutral).
            - park_hits_factor (float): Hits factor (1.0 = neutral).
            Optional columns (will default to neutral if absent):
            - sample_years (int): Years of data behind the factor.

    Returns:
        Dict with keys:
            - park_run_factor (float): Multiplicative run environment factor
            - park_hr_factor (float): Multiplicative HR factor
            - park_hits_factor (float): Multiplicative hits factor
            - is_hitters_park (bool): park_run_factor > HITTERS_PARK_THRESHOLD
            - is_pitchers_park (bool): park_run_factor < PITCHERS_PARK_THRESHOLD
            - is_coors (bool): True if venue is Coors Field
            - venue_found (bool): Whether venue was found in park_factors_df
    """
    is_coors = (venue or "").strip().lower() in COORS_VENUES

    result = {
        "park_run_factor": NEUTRAL_RUN_FACTOR,
        "park_hr_factor": NEUTRAL_HR_FACTOR,
        "park_hits_factor": NEUTRAL_HITS_FACTOR,
        "is_hitters_park": False,
        "is_pitchers_park": False,
        "is_coors": is_coors,
        "venue_found": False,
    }

    if not venue:
        logger.warning("get_park_features: venue is empty, returning neutral values")
        return result

    if park_factors_df is None or park_factors_df.empty:
        logger.warning(
            "get_park_features: park_factors_df is empty for venue '%s'", venue
        )
        # Coors-specific override even without data
        if is_coors:
            result["park_run_factor"] = 1.15
            result["park_hr_factor"] = 1.18
            result["park_hits_factor"] = 1.10
            result["is_hitters_park"] = True
        return result

    # Try exact match first, then case-insensitive
    park_rows = park_factors_df[park_factors_df["venue"] == venue]
    if park_rows.empty:
        park_rows = park_factors_df[
            park_factors_df["venue"].str.lower() == venue.lower()
        ]

    if park_rows.empty:
        logger.debug("get_park_features: venue '%s' not found in park_factors_df", venue)
        if is_coors:
            result["park_run_factor"] = 1.15
            result["park_hr_factor"] = 1.18
            result["park_hits_factor"] = 1.10
            result["is_hitters_park"] = True
        return result

    row = park_rows.iloc[0]

    run_factor = float(row.get("park_run_factor", NEUTRAL_RUN_FACTOR) or NEUTRAL_RUN_FACTOR)
    hr_factor = float(row.get("park_hr_factor", NEUTRAL_HR_FACTOR) or NEUTRAL_HR_FACTOR)
    hits_factor = float(row.get("park_hits_factor", NEUTRAL_HITS_FACTOR) or NEUTRAL_HITS_FACTOR)

    # Clamp to reasonable range
    run_factor = max(0.70, min(1.40, run_factor))
    hr_factor = max(0.50, min(1.60, hr_factor))
    hits_factor = max(0.80, min(1.25, hits_factor))

    result.update(
        {
            "park_run_factor": round(run_factor, 4),
            "park_hr_factor": round(hr_factor, 4),
            "park_hits_factor": round(hits_factor, 4),
            "is_hitters_park": run_factor > HITTERS_PARK_THRESHOLD,
            "is_pitchers_park": run_factor < PITCHERS_PARK_THRESHOLD,
            "is_coors": is_coors,
            "venue_found": True,
        }
    )

    logger.debug(
        "get_park_features: venue=%s run=%.3f hr=%.3f hits=%.3f hitter=%s pitcher=%s coors=%s",
        venue,
        result["park_run_factor"],
        result["park_hr_factor"],
        result["park_hits_factor"],
        result["is_hitters_park"],
        result["is_pitchers_park"],
        result["is_coors"],
    )
    return result
