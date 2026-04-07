"""
MLB call-up uncertainty features.

Recent call-ups from the minors have extremely limited MLB sample sizes.
This module flags such pitchers and widens confidence intervals accordingly,
preventing the model from over-confidently projecting performance based on
small or noisy samples.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CALLUP_UNCERTAINTY_IP_THRESHOLD

logger = logging.getLogger(__name__)

# IP thresholds for sample-size classification
ADEQUATE_IP_THRESHOLD: float = 50.0   # ≥ 50 IP → adequate sample
SMALL_IP_THRESHOLD: float = CALLUP_UNCERTAINTY_IP_THRESHOLD  # from config (default 10)
# < SMALL_IP_THRESHOLD → 'tiny'; SMALL_IP_THRESHOLD–ADEQUATE_IP_THRESHOLD → 'small'

# CI widening multiplier for fresh call-ups
CALLUP_CI_FACTOR: float = 1.5


def classify_sample_size(ip: float) -> str:
    """
    Classify a pitcher's MLB innings-pitched total into a sample-size tier.

    Tiers:
        - 'adequate': ip >= ADEQUATE_IP_THRESHOLD (50 IP) — reliable sample.
        - 'small': CALLUP_UNCERTAINTY_IP_THRESHOLD <= ip < 50 — limited but
          usable; flag for monitoring.
        - 'tiny': ip < CALLUP_UNCERTAINTY_IP_THRESHOLD — fresh call-up or
          extremely limited MLB exposure; high uncertainty.

    Args:
        ip: Total MLB innings pitched (float).

    Returns:
        One of 'adequate', 'small', or 'tiny'.
    """
    if ip >= ADEQUATE_IP_THRESHOLD:
        return "adequate"
    elif ip >= SMALL_IP_THRESHOLD:
        return "small"
    else:
        return "tiny"


def compute_callup_features(
    sp_id: int | str,
    stats_df: pd.DataFrame,
) -> dict:
    """
    Compute call-up uncertainty features for a starting pitcher.

    Looks up the pitcher's total MLB innings pitched from stats_df and
    determines whether they qualify as a "fresh call-up" with high prediction
    uncertainty.

    Args:
        sp_id: Starting pitcher identifier (matches player_id in stats_df).
        stats_df: DataFrame of pitcher stats with columns:
            - player_id (int/str)
            - mlb_ip (float): Total MLB innings pitched (career or rolling season).
              Alternatively, 'ip' column is accepted as a fallback.

    Returns:
        Dict with keys:
            - is_fresh_callup (bool): True if mlb_ip < CALLUP_UNCERTAINTY_IP_THRESHOLD.
            - sample_size_flag (bool): Same as is_fresh_callup (convenience alias).
            - ci_widening_factor (float): CALLUP_CI_FACTOR (1.5) if fresh callup,
              else 1.0.
            - mlb_ip (float): The pitcher's total MLB innings pitched (0.0 if
              not found in stats_df).
            - callup_uncertainty_note (str): Human-readable explanation of the
              sample-size classification and any widening applied.
    """
    mlb_ip: float = 0.0
    found_in_stats = False

    if stats_df is not None and not stats_df.empty and "player_id" in stats_df.columns:
        sp_rows = stats_df[stats_df["player_id"] == sp_id]
        if not sp_rows.empty:
            row = sp_rows.iloc[0]
            # Prefer 'mlb_ip' column; fall back to generic 'ip'
            if "mlb_ip" in row.index and pd.notna(row["mlb_ip"]):
                mlb_ip = float(row["mlb_ip"])
            elif "ip" in row.index and pd.notna(row["ip"]):
                mlb_ip = float(row["ip"])
            found_in_stats = True
        else:
            logger.debug(
                "compute_callup_features: sp_id=%s not found in stats_df", sp_id
            )
    else:
        logger.debug(
            "compute_callup_features: stats_df is None/empty or missing player_id column"
        )

    mlb_ip = max(0.0, mlb_ip)  # guard against negative values

    sample_class = classify_sample_size(mlb_ip)
    is_fresh_callup: bool = sample_class == "tiny"
    sample_size_flag: bool = is_fresh_callup

    ci_widening_factor: float = CALLUP_CI_FACTOR if is_fresh_callup else 1.0

    # Build human-readable note
    if not found_in_stats:
        callup_uncertainty_note = (
            f"Pitcher {sp_id} not found in stats_df. Assuming 0.0 MLB IP "
            f"(treated as fresh call-up). CI widened by {CALLUP_CI_FACTOR}x."
        )
    elif is_fresh_callup:
        callup_uncertainty_note = (
            f"Fresh call-up: {mlb_ip:.1f} MLB IP (threshold: "
            f"{CALLUP_UNCERTAINTY_IP_THRESHOLD} IP). Sample size is 'tiny'. "
            f"Confidence interval widened by {CALLUP_CI_FACTOR}x to account for "
            f"high prediction uncertainty."
        )
    elif sample_class == "small":
        callup_uncertainty_note = (
            f"Small sample: {mlb_ip:.1f} MLB IP (adequate threshold: "
            f"{ADEQUATE_IP_THRESHOLD} IP). Sample size flagged as 'small'. "
            f"No CI widening applied but results should be interpreted cautiously."
        )
    else:
        callup_uncertainty_note = (
            f"Adequate sample: {mlb_ip:.1f} MLB IP (>= {ADEQUATE_IP_THRESHOLD} IP). "
            f"Normal confidence interval applies."
        )

    result = {
        "is_fresh_callup": is_fresh_callup,
        "sample_size_flag": sample_size_flag,
        "ci_widening_factor": ci_widening_factor,
        "mlb_ip": round(mlb_ip, 2),
        "callup_uncertainty_note": callup_uncertainty_note,
    }

    logger.debug(
        "compute_callup_features: sp_id=%s mlb_ip=%.2f class=%s fresh=%s ci=%.1f",
        sp_id, mlb_ip, sample_class, is_fresh_callup, ci_widening_factor,
    )
    return result
