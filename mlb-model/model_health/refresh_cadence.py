import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from datetime import datetime
from typing import List, Tuple, Optional

from config import CLV_EROSION_TRIGGER, MANDATORY_RETRAIN_DATES, FEATURE_DRIFT_THRESHOLD
from tracker.db import get_session, GroupAttributionHistory, RetrainLog


def check_retrain_needed(
    model_history_df: Optional[pd.DataFrame] = None,
    bets_df: Optional[pd.DataFrame] = None,
) -> List[Tuple[str, str, str]]:
    """
    Check all retrain triggers.

    Parameters
    ----------
    model_history_df : DataFrame with columns model_version, train_auc, cv_auc, run_date
    bets_df : DataFrame with columns clv, edge, bet_date

    Returns
    -------
    List of (trigger_type, severity, note) tuples.
      severity: 'critical', 'warning', 'info'
    """
    triggers = []

    # 1. CLV erosion check
    if bets_df is not None and not bets_df.empty and 'clv' in bets_df.columns:
        from model_health.edge_expiration import detect_edge_expiration
        expired = detect_edge_expiration(bets_df, trigger=CLV_EROSION_TRIGGER)
        if expired:
            triggers.append((
                'CLV_EROSION',
                'critical',
                f'CLV has been negative for the last {CLV_EROSION_TRIGGER} bets. '
                f'Edge has expired — immediate retrain required.',
            ))
        else:
            # Check rolling trend
            settled = bets_df.dropna(subset=['clv'])
            if len(settled) >= 50:
                recent_50 = settled.tail(50)
                avg_recent_clv = float(recent_50['clv'].mean())
                if avg_recent_clv < 0:
                    triggers.append((
                        'CLV_DECLINING',
                        'warning',
                        f'Avg CLV over last 50 bets is {avg_recent_clv:.3f}. '
                        f'Consider retraining soon.',
                    ))

    # 2. Mandatory retrain dates
    today_mmdd = datetime.utcnow().strftime('%m-%d')
    for mandatory_date in MANDATORY_RETRAIN_DATES:
        if today_mmdd == mandatory_date:
            triggers.append((
                'MANDATORY_DATE',
                'info',
                f'Mandatory annual retrain date ({mandatory_date}) reached. '
                f'Retrain with full offseason data.',
            ))

    # 3. AUC overfit check
    if model_history_df is not None and not model_history_df.empty:
        from config import OVERFIT_AUC_GAP_THRESHOLD
        if 'train_auc' in model_history_df.columns and 'cv_auc' in model_history_df.columns:
            latest = model_history_df.sort_values('run_date').iloc[-1]
            gap = float(latest['train_auc']) - float(latest['cv_auc'])
            if gap > OVERFIT_AUC_GAP_THRESHOLD:
                triggers.append((
                    'OVERFIT_DETECTED',
                    'critical',
                    f'Train AUC - CV AUC gap is {gap:.4f} (threshold: {OVERFIT_AUC_GAP_THRESHOLD}). '
                    f'Model is overfitting — retrain with regularization.',
                ))

    # 4. Feature drift
    # This is triggered externally (drift report feeds in), but we flag if threshold exceeded
    # (actual PSI values would be passed here in production)

    # 5. Group attribution drift
    db_session = get_session()
    try:
        drift_triggers = check_group_attribution_drift(db_session)
        triggers.extend(drift_triggers)
    finally:
        db_session.close()

    return triggers


def check_group_attribution_drift(db_session=None) -> List[Tuple[str, str, str]]:
    """
    Load group attribution history and detect if top-2 group dropped below top-5.
    Compares most recent run vs prior run.

    Returns list of (trigger_type, severity, note) tuples.
    """
    own_session = db_session is None
    if own_session:
        db_session = get_session()

    triggers = []
    try:
        rows = (
            db_session.query(GroupAttributionHistory)
            .order_by(GroupAttributionHistory.run_date.desc())
            .all()
        )

        if not rows:
            return triggers

        # Group by run_date
        from collections import defaultdict
        runs = defaultdict(list)
        for r in rows:
            run_key = r.run_date.date() if r.run_date else 'unknown'
            runs[run_key].append(r)

        sorted_runs = sorted(runs.keys(), reverse=True)
        if len(sorted_runs) < 2:
            return triggers

        # Most recent run rankings
        recent_run = runs[sorted_runs[0]]
        recent_sorted = sorted(recent_run, key=lambda x: x.shap_pct or 0, reverse=True)
        recent_groups = [r.group_name for r in recent_sorted]

        # Prior run rankings
        prior_run = runs[sorted_runs[1]]
        prior_sorted = sorted(prior_run, key=lambda x: x.shap_pct or 0, reverse=True)
        prior_top2 = [r.group_name for r in prior_sorted[:2]]

        # Check if prior top-2 groups are now outside top-5 in recent run
        for group in prior_top2:
            if group in recent_groups:
                current_rank = recent_groups.index(group) + 1
                if current_rank > 5:
                    triggers.append((
                        'GROUP_ATTRIBUTION_DRIFT',
                        'warning',
                        f'Feature group "{group}" was top-2 last run but is now rank {current_rank}. '
                        f'Model attribution has shifted — investigate or retrain.',
                    ))
            else:
                triggers.append((
                    'GROUP_ATTRIBUTION_DRIFT',
                    'warning',
                    f'Feature group "{group}" was previously top-2 but is missing from recent run. '
                    f'Possible feature pipeline issue.',
                ))

    finally:
        if own_session:
            db_session.close()

    return triggers


def schedule_retrain(
    trigger_reason: str,
    db_session=None,
) -> int:
    """
    Log a retrain event as scheduled.
    Returns the new RetrainLog entry id.
    """
    own_session = db_session is None
    if own_session:
        db_session = get_session()
    try:
        entry = RetrainLog(
            trigger_reason=trigger_reason,
            scheduled_at=datetime.utcnow(),
            status='scheduled',
        )
        db_session.add(entry)
        db_session.commit()
        db_session.refresh(entry)
        return entry.id
    finally:
        if own_session:
            db_session.close()
