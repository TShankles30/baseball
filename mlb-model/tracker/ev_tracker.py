import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any

from tracker.db import get_session, EVLog


def log_ev(
    bet_id: int,
    model_edge: float,
    market_edge: float,
    ev_gap: float,
    session=None,
) -> int:
    """
    Record EV at time of bet.
    - model_edge: edge computed from model probability vs market odds
    - market_edge: edge implied by line movement / sharp consensus
    - ev_gap: model_edge - market_edge (how much model disagrees with market)
    Returns the new EVLog entry id.
    """
    own_session = session is None
    if own_session:
        session = get_session()
    try:
        entry = EVLog(
            bet_id=bet_id,
            model_edge=float(model_edge),
            market_edge=float(market_edge),
            ev_gap=float(ev_gap),
            logged_at=datetime.utcnow(),
        )
        session.add(entry)
        session.commit()
        session.refresh(entry)
        return entry.id
    finally:
        if own_session:
            session.close()


def ev_drift_report(bets_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze correlation between EV at bet time and actual CLV.
    Expects bets_df to have columns: edge (EV at bet time) and clv.

    Returns dict:
      - correlation_edge_clv: Pearson correlation between edge and CLV
      - edge_clv_scatter: list of {edge, clv} for top/bottom deciles
      - avg_edge: mean edge
      - avg_clv: mean CLV
      - edge_predictive: bool (True if correlation >= 0.3)
      - interpretation: natural language summary
    """
    if bets_df is None or bets_df.empty:
        return {
            'correlation_edge_clv': None,
            'avg_edge': None,
            'avg_clv': None,
            'edge_predictive': None,
            'interpretation': 'No data available.',
            'n_bets': 0,
        }

    # Only settled bets with both edge and clv
    settled = bets_df.dropna(subset=['edge', 'clv']).copy()
    if settled.empty:
        return {
            'correlation_edge_clv': None,
            'avg_edge': None,
            'avg_clv': None,
            'edge_predictive': None,
            'interpretation': 'No settled bets with CLV data.',
            'n_bets': 0,
        }

    corr = float(settled['edge'].corr(settled['clv']))
    avg_edge = float(settled['edge'].mean())
    avg_clv = float(settled['clv'].mean())
    edge_predictive = corr >= 0.30

    # Sample scatter: top 5 and bottom 5 by edge
    top5 = settled.nlargest(5, 'edge')[['edge', 'clv']].to_dict('records')
    bot5 = settled.nsmallest(5, 'edge')[['edge', 'clv']].to_dict('records')

    if edge_predictive:
        interp = (
            f'Edge at bet time correlates with CLV ({corr:.2f}). '
            f'Model pricing is predictive of line movement. Keep using this model.'
        )
    elif corr > 0:
        interp = (
            f'Weak positive correlation ({corr:.2f}) between edge and CLV. '
            f'Model shows some but limited ability to predict line movement.'
        )
    else:
        interp = (
            f'Negative/no correlation ({corr:.2f}) between edge and CLV. '
            f'Model edge is not being validated by market movement — review model calibration.'
        )

    return {
        'correlation_edge_clv': round(corr, 4),
        'avg_edge': round(avg_edge, 4),
        'avg_clv': round(avg_clv, 4),
        'edge_predictive': edge_predictive,
        'top5_edge_bets': top5,
        'bottom5_edge_bets': bot5,
        'interpretation': interp,
        'n_bets': int(len(settled)),
    }


def edge_decay_by_timing(bets_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Show average edge (EV) by timing_bucket to detect edge decay over time.
    Higher avg edge for later timing buckets (closer to game) could indicate
    sharps move lines early, or vice versa.

    Returns dict of timing_bucket -> {avg_edge, avg_clv, n, avg_clv_positive_rate}
    """
    if bets_df is None or bets_df.empty:
        return {}

    if 'timing_bucket' not in bets_df.columns or 'edge' not in bets_df.columns:
        return {}

    result = {}
    for bucket, grp in bets_df.groupby('timing_bucket'):
        bucket_data = grp.dropna(subset=['edge'])
        if bucket_data.empty:
            continue

        avg_edge = float(bucket_data['edge'].mean())
        n = int(len(bucket_data))

        avg_clv = None
        clv_positive_rate = None
        if 'clv' in bucket_data.columns:
            clv_settled = bucket_data.dropna(subset=['clv'])
            if not clv_settled.empty:
                avg_clv = float(clv_settled['clv'].mean())
                clv_positive_rate = float((clv_settled['clv'] > 0).mean())

        result[str(bucket)] = {
            'avg_edge': round(avg_edge, 4),
            'avg_clv': round(avg_clv, 4) if avg_clv is not None else None,
            'n': n,
            'clv_positive_rate': round(clv_positive_rate, 4) if clv_positive_rate is not None else None,
        }

    return result
