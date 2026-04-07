"""
models/confidence_intervals.py
Bootstrap confidence intervals and CI widening utilities.
"""
from __future__ import annotations

import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BOOTSTRAP_ITERATIONS, WIDE_CONFIDENCE_THRESHOLD

logger = logging.getLogger(__name__)


def bootstrap_ci(
    model,
    X: np.ndarray,
    y: np.ndarray,
    n_iterations: int = BOOTSTRAP_ITERATIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bootstrap confidence interval for model predictions.

    For each bootstrap iteration, a sample (with replacement) of size len(y)
    is drawn from (X, y).  The model is re-fitted on the sample, then
    predictions are generated for the original X.  The 2.5th and 97.5th
    percentiles across iterations define the 95% CI.

    Parameters
    ----------
    model       : sklearn-compatible model with .fit(X, y) and .predict_proba(X)
                  or .predict(X)
    X           : np.ndarray shape (n_samples, n_features)
    y           : np.ndarray shape (n_samples,)
    n_iterations: int  Number of bootstrap iterations (default: BOOTSTRAP_ITERATIONS)

    Returns
    -------
    (lower_95, upper_95) each np.ndarray of shape (n_samples,)
    """
    if len(X) == 0 or len(y) == 0:
        raise ValueError("X and y must be non-empty arrays.")
    if len(X) != len(y):
        raise ValueError(f"X and y must have the same length; got {len(X)} vs {len(y)}.")

    n_samples = len(y)
    all_preds = np.zeros((n_iterations, n_samples), dtype=np.float64)

    for i in range(n_iterations):
        indices = np.random.randint(0, n_samples, size=n_samples)
        X_boot = X[indices]
        y_boot = y[indices]

        # Clone-fit the model
        try:
            from sklearn.base import clone
            boot_model = clone(model)
        except Exception:
            # Fallback: some models don't support sklearn clone
            import copy
            boot_model = copy.deepcopy(model)

        try:
            boot_model.fit(X_boot, y_boot)
        except Exception as exc:
            logger.warning("Bootstrap iteration %d fit failed: %s", i, exc)
            # Use base model predictions as fallback
            all_preds[i] = _model_predict(model, X)
            continue

        all_preds[i] = _model_predict(boot_model, X)

    lower_95 = np.percentile(all_preds, 2.5, axis=0)
    upper_95 = np.percentile(all_preds, 97.5, axis=0)
    return lower_95, upper_95


def compute_ci_widening_factor(*widening_factors: float) -> float:
    """
    Compute the CI widening factor by taking the MAX of all input factors.

    Rationale: uncertainty sources are often mutually exclusive worst-cases;
    taking the product would double-count.  Taking the max ensures the most
    uncertain signal dominates without over-widening.

    Examples
    --------
    >>> compute_ci_widening_factor(1.3, 1.5, 1.25)
    1.5
    >>> compute_ci_widening_factor(1.0)
    1.0
    >>> compute_ci_widening_factor()
    1.0

    Parameters
    ----------
    *widening_factors : float  One or more multiplicative widening factors (>= 1.0)

    Returns
    -------
    float – maximum of all provided factors, or 1.0 if none provided
    """
    if not widening_factors:
        return 1.0
    for f in widening_factors:
        if f < 1.0:
            logger.warning(
                "CI widening factor %.4f is < 1.0; this would narrow the CI. "
                "Expected values >= 1.0.",
                f,
            )
    return float(max(widening_factors))


def wide_ci_flag(
    lower: float,
    upper: float,
    threshold: float = WIDE_CONFIDENCE_THRESHOLD,
) -> bool:
    """
    Return True if the CI width exceeds the threshold.

    Parameters
    ----------
    lower     : float  Lower bound of the confidence interval (probability)
    upper     : float  Upper bound of the confidence interval (probability)
    threshold : float  Width threshold (default: WIDE_CONFIDENCE_THRESHOLD from config)

    Returns
    -------
    bool – True if (upper - lower) > threshold
    """
    width = upper - lower
    return bool(width > threshold)


def apply_ci_widening(
    base_lower: float,
    base_upper: float,
    base_prob: float,
    widening_factor: float,
) -> tuple[float, float]:
    """
    Widen a confidence interval symmetrically around base_prob.

    The half-width of the original CI is scaled by widening_factor; both
    bounds are then expanded outward from base_prob by the new half-width.

    Parameters
    ----------
    base_lower      : float  Original lower bound (probability)
    base_upper      : float  Original upper bound (probability)
    base_prob       : float  Central probability estimate
    widening_factor : float  Multiplicative factor (>= 1.0 widens; < 1.0 narrows)

    Returns
    -------
    (new_lower, new_upper) tuple of floats clamped to [0.001, 0.999]

    Examples
    --------
    >>> apply_ci_widening(0.42, 0.58, 0.50, 1.5)
    (0.38, 0.62)
    """
    orig_half_width = (base_upper - base_lower) / 2.0
    new_half_width = orig_half_width * widening_factor

    new_lower = base_prob - new_half_width
    new_upper = base_prob + new_half_width

    new_lower = float(np.clip(new_lower, 0.001, 0.999))
    new_upper = float(np.clip(new_upper, 0.001, 0.999))

    # Ensure ordering is preserved after clamping
    if new_lower > new_upper:
        new_lower, new_upper = new_upper, new_lower

    return new_lower, new_upper


# ── Private helpers ────────────────────────────────────────────────────────────

def _model_predict(model, X: np.ndarray) -> np.ndarray:
    """
    Attempt predict_proba first (class 1), fall back to predict.
    Returns a 1-D array of floats.
    """
    try:
        proba = model.predict_proba(X)
        # Binary classifier: return P(class=1)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype(np.float64)
        return proba.ravel().astype(np.float64)
    except AttributeError:
        return np.array(model.predict(X), dtype=np.float64).ravel()
