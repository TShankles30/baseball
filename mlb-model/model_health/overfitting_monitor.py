import pandas as pd
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
from datetime import datetime
from typing import Optional, Dict, Any

from config import OVERFIT_AUC_GAP_THRESHOLD
from tracker.db import get_session, ModelHealth


def check_overfit(train_auc: float, cv_auc: float) -> float:
    """
    Check if the gap between train AUC and cross-validation AUC exceeds threshold.
    Raises ValueError if gap > OVERFIT_AUC_GAP_THRESHOLD.
    Returns the gap value on success.
    """
    gap = train_auc - cv_auc
    if gap > OVERFIT_AUC_GAP_THRESHOLD:
        raise ValueError(
            f'Overfitting detected: train_auc={train_auc:.4f}, cv_auc={cv_auc:.4f}, '
            f'gap={gap:.4f} exceeds threshold={OVERFIT_AUC_GAP_THRESHOLD}. '
            f'Reduce model complexity or add regularization.'
        )
    return round(gap, 4)


def track_overfit_history(
    model_version: str,
    model_type: str,
    train_auc: float,
    cv_auc: float,
    db_session=None,
    group_attribution: Optional[dict] = None,
) -> int:
    """
    Save model overfitting metrics to the ModelHealth table.

    Parameters
    ----------
    model_version : str
        Version tag (e.g. '2025-04-01').
    model_type : str
        e.g. 'moneyline', 'total', 'f5'.
    train_auc : float
    cv_auc : float
    db_session : SQLAlchemy session (optional — created if not provided).
    group_attribution : dict of {group_name: shap_pct} (optional).

    Returns
    -------
    int: id of the new ModelHealth record.
    """
    own_session = db_session is None
    if own_session:
        db_session = get_session()

    try:
        gap = train_auc - cv_auc
        entry = ModelHealth(
            model_type=model_type,
            version=model_version,
            train_auc=float(train_auc),
            cv_auc=float(cv_auc),
            overfit_gap=float(gap),
            run_date=datetime.utcnow(),
            group_attribution_json=json.dumps(group_attribution) if group_attribution else None,
        )
        db_session.add(entry)
        db_session.commit()
        db_session.refresh(entry)
        return entry.id
    finally:
        if own_session:
            db_session.close()


def overfit_trend_report(model_history_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze whether overfitting is trending worse over model versions.

    Parameters
    ----------
    model_history_df : DataFrame with columns:
      version, model_type, train_auc, cv_auc, overfit_gap, run_date

    Returns
    -------
    dict:
      - latest_gap: float
      - avg_gap_all: float
      - avg_gap_last_5: float
      - gap_trend: 'improving', 'stable', or 'worsening'
      - n_versions: int
      - overfit_flag: bool (latest gap > threshold)
      - versions_over_threshold: list of version strings
      - interpretation: str
    """
    if model_history_df is None or model_history_df.empty:
        return {
            'latest_gap': None,
            'avg_gap_all': None,
            'avg_gap_last_5': None,
            'gap_trend': 'unknown',
            'n_versions': 0,
            'overfit_flag': False,
            'versions_over_threshold': [],
            'interpretation': 'No model history available.',
        }

    df = model_history_df.copy()
    if 'run_date' in df.columns:
        df = df.sort_values('run_date')

    # Compute gap if not present
    if 'overfit_gap' not in df.columns:
        df['overfit_gap'] = df['train_auc'] - df['cv_auc']

    n_versions = len(df)
    latest_gap = float(df['overfit_gap'].iloc[-1])
    avg_gap_all = float(df['overfit_gap'].mean())
    avg_gap_last_5 = float(df['overfit_gap'].tail(5).mean())

    # Trend: compare avg of last-3 vs prior
    if n_versions >= 6:
        recent = float(df['overfit_gap'].tail(3).mean())
        prior = float(df['overfit_gap'].iloc[-6:-3].mean())
        if recent < prior - 0.005:
            gap_trend = 'improving'
        elif recent > prior + 0.005:
            gap_trend = 'worsening'
        else:
            gap_trend = 'stable'
    elif n_versions >= 2:
        if df['overfit_gap'].iloc[-1] < df['overfit_gap'].iloc[-2]:
            gap_trend = 'improving'
        elif df['overfit_gap'].iloc[-1] > df['overfit_gap'].iloc[-2]:
            gap_trend = 'worsening'
        else:
            gap_trend = 'stable'
    else:
        gap_trend = 'stable'

    overfit_flag = latest_gap > OVERFIT_AUC_GAP_THRESHOLD

    versions_over_threshold = []
    if 'version' in df.columns:
        versions_over_threshold = df[df['overfit_gap'] > OVERFIT_AUC_GAP_THRESHOLD]['version'].tolist()

    # Interpretation
    if overfit_flag and gap_trend == 'worsening':
        interpretation = (
            f'CRITICAL: Overfitting is worsening. Latest gap = {latest_gap:.4f} '
            f'(threshold: {OVERFIT_AUC_GAP_THRESHOLD}). Immediate action required: '
            f'increase regularization, reduce features, or collect more training data.'
        )
    elif overfit_flag:
        interpretation = (
            f'WARNING: Current model gap ({latest_gap:.4f}) exceeds threshold. '
            f'Trend is {gap_trend}. Review feature set and model complexity.'
        )
    elif gap_trend == 'worsening':
        interpretation = (
            f'MONITOR: Gap trend is worsening ({avg_gap_last_5:.4f} avg last 5) '
            f'but still below threshold. Watch closely.'
        )
    else:
        interpretation = (
            f'Model overfitting is under control. Gap = {latest_gap:.4f}, trend: {gap_trend}.'
        )

    return {
        'latest_gap': round(latest_gap, 4),
        'avg_gap_all': round(avg_gap_all, 4),
        'avg_gap_last_5': round(avg_gap_last_5, 4),
        'gap_trend': gap_trend,
        'n_versions': n_versions,
        'overfit_flag': overfit_flag,
        'versions_over_threshold': versions_over_threshold,
        'threshold': OVERFIT_AUC_GAP_THRESHOLD,
        'interpretation': interpretation,
    }
