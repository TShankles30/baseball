"""
Multicollinearity detection and pruning using Variance Inflation Factor (VIF).

High VIF features inflate coefficient variance and degrade model calibration.
This module iteratively removes the highest-VIF non-core feature until all
remaining features satisfy the VIF threshold.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import VIF_THRESHOLD, CORE_FEATURES

logger = logging.getLogger(__name__)


def compute_vif(feature_df: pd.DataFrame) -> dict[str, float]:
    """
    Compute the Variance Inflation Factor (VIF) for every column in feature_df.

    VIF measures how much the variance of an estimated regression coefficient
    is inflated due to multicollinearity with other predictors:
        VIF_i = 1 / (1 - R²_i)
    where R²_i is the R² from regressing feature i on all other features.

    A VIF of 1 indicates no correlation; values above VIF_THRESHOLD (typically
    10.0) suggest problematic collinearity.

    Args:
        feature_df: DataFrame where each column is a numeric predictor feature.
            All columns must be numeric and free of NaN values. Non-numeric
            columns are dropped with a warning.

    Returns:
        Dict mapping feature name → VIF score (float). Returns an empty dict
        if feature_df has fewer than 2 columns (VIF is undefined for a single
        feature).
    """
    if feature_df is None or feature_df.empty:
        logger.warning("compute_vif: feature_df is None or empty, returning {}")
        return {}

    # Drop non-numeric columns
    numeric_df = feature_df.select_dtypes(include=[np.number])
    dropped = set(feature_df.columns) - set(numeric_df.columns)
    if dropped:
        logger.warning("compute_vif: dropping non-numeric columns: %s", dropped)

    # Drop columns with zero variance (would cause singular matrix)
    zero_var_cols = numeric_df.columns[numeric_df.std() == 0].tolist()
    if zero_var_cols:
        logger.warning(
            "compute_vif: dropping zero-variance columns (VIF undefined): %s",
            zero_var_cols,
        )
        numeric_df = numeric_df.drop(columns=zero_var_cols)

    if numeric_df.shape[1] < 2:
        logger.warning(
            "compute_vif: need >= 2 numeric columns to compute VIF "
            "(have %d); returning {}",
            numeric_df.shape[1],
        )
        return {}

    # Handle NaN values: drop rows with any NaN
    clean_df = numeric_df.dropna()
    if clean_df.empty:
        logger.warning("compute_vif: no complete rows after dropping NaNs, returning {}")
        return {}

    if len(clean_df) < clean_df.shape[1]:
        logger.warning(
            "compute_vif: n_rows (%d) < n_features (%d); VIF results may be unreliable",
            len(clean_df), clean_df.shape[1],
        )

    feature_array = clean_df.values
    vif_dict: dict[str, float] = {}

    for i, col in enumerate(clean_df.columns):
        try:
            vif_val = variance_inflation_factor(feature_array, i)
            vif_dict[col] = round(float(vif_val), 4)
        except Exception as exc:
            logger.warning("compute_vif: failed to compute VIF for '%s': %s", col, exc)
            vif_dict[col] = float("nan")

    logger.debug(
        "compute_vif: computed VIF for %d features; max=%.2f",
        len(vif_dict),
        max((v for v in vif_dict.values() if not np.isnan(v)), default=0.0),
    )
    return vif_dict


def prune_high_vif_features(
    feature_df: pd.DataFrame,
    threshold: float = VIF_THRESHOLD,
    core_features: list[str] = CORE_FEATURES,
    max_iterations: int = 10,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Iteratively remove the highest-VIF feature until all VIFs are below threshold.

    Core features (defined in CORE_FEATURES) are NEVER removed regardless of
    their VIF score, as they are domain-critical predictors.

    The algorithm:
        1. Compute VIF for all features in the current set.
        2. If the maximum VIF among non-core features exceeds threshold,
           remove that feature.
        3. Repeat until all non-core features have VIF < threshold, or
           max_iterations is reached.

    Args:
        feature_df: DataFrame of numeric predictor features.
        threshold: VIF threshold above which features are pruned.
            Defaults to VIF_THRESHOLD from config.
        core_features: List of feature names that must never be removed.
            Defaults to CORE_FEATURES from config.
        max_iterations: Maximum number of pruning iterations (safety guard).

    Returns:
        Tuple of:
            - pruned_df (pd.DataFrame): Feature DataFrame with high-VIF columns
              removed.
            - removed_features (list[str]): Names of all removed features in
              removal order.
    """
    if feature_df is None or feature_df.empty:
        logger.warning("prune_high_vif_features: feature_df is None or empty")
        return feature_df, []

    core_set = set(core_features or [])
    current_df = feature_df.copy()
    removed_features: list[str] = []

    for iteration in range(1, max_iterations + 1):
        vif_dict = compute_vif(current_df)

        if not vif_dict:
            logger.debug(
                "prune_high_vif_features: VIF computation returned empty dict "
                "(iteration %d); stopping",
                iteration,
            )
            break

        # Filter to non-core, non-NaN VIF values
        candidate_vifs = {
            col: vif
            for col, vif in vif_dict.items()
            if col not in core_set and not np.isnan(vif)
        }

        if not candidate_vifs:
            logger.debug(
                "prune_high_vif_features: no prunable features remain (iteration %d)",
                iteration,
            )
            break

        max_vif_col = max(candidate_vifs, key=lambda c: candidate_vifs[c])
        max_vif_val = candidate_vifs[max_vif_col]

        if max_vif_val <= threshold:
            logger.debug(
                "prune_high_vif_features: all non-core VIFs <= %.2f after %d iteration(s)",
                threshold, iteration - 1,
            )
            break

        logger.info(
            "prune_high_vif_features: iteration %d removing '%s' (VIF=%.2f > threshold=%.2f)",
            iteration, max_vif_col, max_vif_val, threshold,
        )
        current_df = current_df.drop(columns=[max_vif_col])
        removed_features.append(max_vif_col)
    else:
        # Reached max_iterations
        remaining_vifs = compute_vif(current_df)
        still_high = [
            col for col, vif in remaining_vifs.items()
            if col not in core_set and vif > threshold
        ]
        if still_high:
            logger.warning(
                "prune_high_vif_features: reached max_iterations=%d; "
                "features still above threshold: %s",
                max_iterations, still_high,
            )

    logger.info(
        "prune_high_vif_features: removed %d feature(s): %s",
        len(removed_features), removed_features,
    )
    return current_df, removed_features


def vif_report(vif_dict: dict[str, float]) -> str:
    """
    Generate a formatted, human-readable VIF report.

    Features are sorted from highest to lowest VIF. Features with VIF above
    VIF_THRESHOLD are annotated with a warning indicator.

    Args:
        vif_dict: Dict mapping feature name → VIF score, as returned by
            compute_vif().

    Returns:
        Multi-line formatted string report.
    """
    if not vif_dict:
        return "VIF Report: No features to report.\n"

    lines = [
        "=" * 60,
        f"  Variance Inflation Factor (VIF) Report",
        f"  Threshold: {VIF_THRESHOLD:.1f}  |  Features: {len(vif_dict)}",
        "=" * 60,
        f"  {'Feature':<40} {'VIF':>8}  {'Status'}",
        "-" * 60,
    ]

    sorted_items = sorted(vif_dict.items(), key=lambda x: x[1] if not np.isnan(x[1]) else 0, reverse=True)

    for feature, vif_val in sorted_items:
        if np.isnan(vif_val):
            status = "  [NaN - singular?]"
            vif_str = "    NaN"
        elif vif_val > VIF_THRESHOLD:
            status = "  *** HIGH ***"
            vif_str = f"{vif_val:8.2f}"
        elif vif_val > VIF_THRESHOLD * 0.75:
            status = "  [moderate]"
            vif_str = f"{vif_val:8.2f}"
        else:
            status = "  [OK]"
            vif_str = f"{vif_val:8.2f}"

        lines.append(f"  {feature:<40} {vif_str}{status}")

    # Summary counts
    n_high = sum(
        1 for v in vif_dict.values() if not np.isnan(v) and v > VIF_THRESHOLD
    )
    n_ok = sum(
        1 for v in vif_dict.values() if not np.isnan(v) and v <= VIF_THRESHOLD
    )
    n_nan = sum(1 for v in vif_dict.values() if np.isnan(v))

    lines += [
        "-" * 60,
        f"  OK: {n_ok}  |  High VIF: {n_high}  |  NaN: {n_nan}",
        "=" * 60,
    ]

    return "\n".join(lines) + "\n"
