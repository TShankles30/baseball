import numpy as np
import pandas as pd
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing import Dict, Optional
from config import FEATURE_DRIFT_THRESHOLD


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Compute Population Stability Index (PSI) between expected (training)
    and actual (current) distributions.

    PSI < 0.10  -> stable distribution
    PSI 0.10-0.20 -> slight shift (monitor)
    PSI > 0.20  -> significant shift (retrain likely needed)

    Parameters
    ----------
    expected : array-like
        Reference distribution (training/historical).
    actual : array-like
        Current distribution to compare.
    n_bins : int
        Number of bins for histogram comparison.

    Returns
    -------
    float: PSI score
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    # Drop NaNs
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    # Define bin edges based on expected distribution quantiles
    breakpoints = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    # Ensure unique breakpoints
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0

    # Compute proportion in each bin
    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    # Avoid division by zero or log(0)
    epsilon = 1e-6
    expected_pct = np.where(expected_pct == 0, epsilon, expected_pct)
    actual_pct = np.where(actual_pct == 0, epsilon, actual_pct)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def detect_feature_drift(
    train_features_df: pd.DataFrame,
    current_features_df: pd.DataFrame,
    threshold: float = FEATURE_DRIFT_THRESHOLD,
) -> Dict[str, float]:
    """
    Compute PSI for each numeric feature. Return dict of features
    that exceed the drift threshold.

    Parameters
    ----------
    train_features_df : DataFrame
        Feature distributions from training data.
    current_features_df : DataFrame
        Feature distributions from current/live data.
    threshold : float
        PSI threshold above which drift is flagged (default FEATURE_DRIFT_THRESHOLD).

    Returns
    -------
    dict of {feature_name: psi_score} for features with PSI >= threshold.
    """
    if train_features_df is None or current_features_df is None:
        return {}

    drifted = {}
    common_cols = [
        col for col in train_features_df.columns
        if col in current_features_df.columns
        and pd.api.types.is_numeric_dtype(train_features_df[col])
    ]

    for col in common_cols:
        expected = train_features_df[col].dropna().values
        actual = current_features_df[col].dropna().values

        if len(expected) < 10 or len(actual) < 10:
            # Not enough data to compute PSI reliably
            continue

        psi = compute_psi(expected, actual)
        if psi >= threshold:
            drifted[col] = round(psi, 4)

    return dict(sorted(drifted.items(), key=lambda x: x[1], reverse=True))


def drift_report(feature_drifts: Dict[str, float]) -> str:
    """
    Return a formatted human-readable summary of feature drift.

    Parameters
    ----------
    feature_drifts : dict of {feature_name: psi_score}

    Returns
    -------
    str: formatted report
    """
    if not feature_drifts:
        return (
            'Feature Drift Report\n'
            '====================\n'
            'No feature drift detected. All features within stable range (PSI < 0.10).\n'
        )

    lines = [
        'Feature Drift Report',
        '====================',
        f'Features with significant drift: {len(feature_drifts)}',
        '',
        f'{"Feature":<40} {"PSI Score":<12} {"Severity"}',
        '-' * 65,
    ]

    for feature, psi in sorted(feature_drifts.items(), key=lambda x: x[1], reverse=True):
        if psi > 0.25:
            severity = 'CRITICAL  (retrain strongly recommended)'
        elif psi >= 0.20:
            severity = 'SIGNIFICANT (retrain recommended)'
        elif psi >= 0.10:
            severity = 'SLIGHT (monitor closely)'
        else:
            severity = 'STABLE'

        lines.append(f'{feature:<40} {psi:<12.4f} {severity}')

    lines.extend([
        '',
        'PSI Interpretation:',
        '  < 0.10 : Stable — no action needed',
        '  0.10-0.20: Slight shift — monitor',
        '  > 0.20 : Significant shift — consider retrain',
        '  > 0.25 : Critical shift — retrain immediately',
        '',
        f'Report generated: {pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")}',
    ])

    return '\n'.join(lines)
