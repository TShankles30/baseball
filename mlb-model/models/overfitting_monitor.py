"""
models/overfitting_monitor.py
Monitors for overfitting by tracking train vs. cross-validation AUC gaps.
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Any

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OVERFIT_AUC_GAP_THRESHOLD

logger = logging.getLogger(__name__)


def check_overfit(train_auc: float, cv_auc: float) -> float:
    """
    Check whether a train/CV AUC gap indicates overfitting.

    Parameters
    ----------
    train_auc : float  AUC on the training set
    cv_auc    : float  AUC on the cross-validation / holdout set

    Returns
    -------
    float – the gap (train_auc - cv_auc)

    Raises
    ------
    ValueError if gap > OVERFIT_AUC_GAP_THRESHOLD
    """
    _validate_auc(train_auc, "train_auc")
    _validate_auc(cv_auc, "cv_auc")

    gap = train_auc - cv_auc

    if gap > OVERFIT_AUC_GAP_THRESHOLD:
        raise ValueError(
            f"Overfitting detected: train_auc={train_auc:.4f}, cv_auc={cv_auc:.4f}, "
            f"gap={gap:.4f} exceeds threshold={OVERFIT_AUC_GAP_THRESHOLD:.4f}. "
            "The model is fitting training data too closely and is unlikely to "
            "generalise to live betting markets. Consider: reducing model complexity, "
            "increasing regularisation, adding more training data, or reviewing feature "
            "engineering for data-leakage."
        )

    logger.info(
        "Overfit check passed: train_auc=%.4f, cv_auc=%.4f, gap=%.4f (threshold=%.4f)",
        train_auc,
        cv_auc,
        gap,
        OVERFIT_AUC_GAP_THRESHOLD,
    )
    return gap


def monitor_overfit_over_time(model_history_df: pd.DataFrame) -> dict:
    """
    Analyse overfit trend across model versions.

    Parameters
    ----------
    model_history_df : pd.DataFrame
        Required columns: version, train_auc, cv_auc, run_date

    Returns
    -------
    dict with keys:
        is_trending_worse : bool   – True if gap is increasing over last 3 runs
        current_gap       : float  – Most recent (train_auc - cv_auc)
        max_gap_ever      : float  – Worst gap seen in history
        recommendation    : str    – Human-readable action suggestion
    """
    required_cols = {"version", "train_auc", "cv_auc", "run_date"}
    missing = required_cols - set(model_history_df.columns)
    if missing:
        raise ValueError(
            f"model_history_df is missing required columns: {sorted(missing)}"
        )

    if model_history_df.empty:
        return {
            "is_trending_worse": False,
            "current_gap": 0.0,
            "max_gap_ever": 0.0,
            "recommendation": "No history available. Run at least one model version.",
        }

    df = model_history_df.copy()
    df["run_date"] = pd.to_datetime(df["run_date"])
    df = df.sort_values("run_date").reset_index(drop=True)
    df["gap"] = df["train_auc"] - df["cv_auc"]

    current_gap = float(df["gap"].iloc[-1])
    max_gap_ever = float(df["gap"].max())

    # Trending worse: check last 3 entries for monotonically increasing gap
    recent = df["gap"].tail(3).tolist()
    if len(recent) >= 3:
        is_trending_worse = bool(recent[0] < recent[1] < recent[2])
    elif len(recent) == 2:
        is_trending_worse = bool(recent[0] < recent[1])
    else:
        is_trending_worse = False

    # Build recommendation
    if current_gap > OVERFIT_AUC_GAP_THRESHOLD:
        recommendation = (
            f"CRITICAL: Current gap ({current_gap:.4f}) exceeds threshold "
            f"({OVERFIT_AUC_GAP_THRESHOLD:.4f}). Do NOT deploy this model version. "
            "Increase regularisation (L1/L2 or XGBoost min_child_weight/max_depth), "
            "check for feature leakage, or reduce feature count."
        )
    elif is_trending_worse:
        recommendation = (
            f"WARNING: Overfit gap is trending upward over last {len(recent)} versions "
            f"(current: {current_gap:.4f}). Monitor closely; consider proactive regularisation."
        )
    elif current_gap > OVERFIT_AUC_GAP_THRESHOLD * 0.80:
        recommendation = (
            f"CAUTION: Gap ({current_gap:.4f}) is approaching threshold "
            f"({OVERFIT_AUC_GAP_THRESHOLD:.4f}). Review new features and training data."
        )
    else:
        recommendation = (
            f"OK: Gap ({current_gap:.4f}) is within acceptable range "
            f"(threshold: {OVERFIT_AUC_GAP_THRESHOLD:.4f})."
        )

    return {
        "is_trending_worse": is_trending_worse,
        "current_gap": round(current_gap, 6),
        "max_gap_ever": round(max_gap_ever, 6),
        "recommendation": recommendation,
    }


def overfit_gate(
    train_auc: float,
    cv_auc: float,
    model_type: str,
) -> bool:
    """
    Hard gate: refuses to allow model saving if overfitting is detected.

    This function should be called immediately before any model persistence
    operation.  If the gate fails, it logs a critical error and returns False;
    the caller MUST NOT save the model.

    Parameters
    ----------
    train_auc  : float  AUC on training data
    cv_auc     : float  AUC on cross-validation / holdout data
    model_type : str    Name of the model (for logging)

    Returns
    -------
    bool – True if the model PASSES the gate (safe to save).
           False if overfitting is detected (do NOT save).

    Notes
    -----
    Unlike check_overfit, this function does NOT raise; it is designed
    for use in automated pipelines where exceptions would skip cleanup.
    """
    _validate_auc(train_auc, "train_auc")
    _validate_auc(cv_auc, "cv_auc")

    gap = train_auc - cv_auc

    if gap > OVERFIT_AUC_GAP_THRESHOLD:
        logger.critical(
            "OVERFIT GATE FAILED for model_type='%s': "
            "train_auc=%.4f, cv_auc=%.4f, gap=%.4f > threshold=%.4f. "
            "Model will NOT be saved.",
            model_type,
            train_auc,
            cv_auc,
            gap,
            OVERFIT_AUC_GAP_THRESHOLD,
        )
        return False

    logger.info(
        "Overfit gate PASSED for model_type='%s': "
        "train_auc=%.4f, cv_auc=%.4f, gap=%.4f.",
        model_type,
        train_auc,
        cv_auc,
        gap,
    )
    return True


# ── Private helpers ────────────────────────────────────────────────────────────

def _validate_auc(value: float, name: str) -> None:
    """Raise ValueError if value is outside [0, 1]."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    if not (0.0 <= v <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {v}")
