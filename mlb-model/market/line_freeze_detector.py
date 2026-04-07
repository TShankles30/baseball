"""
Line freeze detection.
A frozen line (no movement for 20+ min within 90 min of game time) may
signal sharp consensus or simply low liquidity.
"""
from __future__ import annotations
import datetime
import glob
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)


def detect_freeze(
    game_id: str,
    recent_snapshots_df: pd.DataFrame,
    freeze_threshold_minutes: int = 20,
) -> dict:
    """
    Detect whether a line has stopped moving.

    Parameters
    ----------
    game_id : str
    recent_snapshots_df : DataFrame with columns [game_id, bet_type, book, price, snapshot_time]
        Should contain last 60+ minutes of snapshots.
    freeze_threshold_minutes : int — declare freeze if line unchanged for this many minutes

    Returns
    -------
    dict: {is_frozen, frozen_bet_types, freeze_duration_minutes, last_move_time}
    """
    game_data = recent_snapshots_df[recent_snapshots_df['game_id'] == game_id].copy()
    if game_data.empty:
        return {'is_frozen': False, 'frozen_bet_types': [], 'freeze_duration_minutes': 0, 'last_move_time': None}

    game_data['snapshot_time'] = pd.to_datetime(game_data['snapshot_time'])
    game_data = game_data.sort_values('snapshot_time')

    frozen_types = []
    max_freeze_duration = 0
    last_move_time = None

    for (bet_type, book), grp in game_data.groupby(['bet_type', 'book']):
        if len(grp) < 2:
            continue
        prices = grp['price'].values
        times  = grp['snapshot_time'].values
        # Find last time price changed
        last_change_idx = 0
        for i in range(1, len(prices)):
            if prices[i] != prices[i - 1]:
                last_change_idx = i
        last_change_time = pd.Timestamp(times[last_change_idx])
        most_recent_time = pd.Timestamp(times[-1])
        duration_min = int((most_recent_time - last_change_time).total_seconds() / 60)
        if duration_min >= freeze_threshold_minutes:
            frozen_types.append(f"{bet_type}@{book}")
            max_freeze_duration = max(max_freeze_duration, duration_min)
        if last_move_time is None or last_change_time > last_move_time:
            last_move_time = last_change_time

    return {
        'is_frozen': len(frozen_types) > 0,
        'frozen_bet_types': frozen_types,
        'freeze_duration_minutes': max_freeze_duration,
        'last_move_time': last_move_time.isoformat() if last_move_time else None,
    }


def freeze_implies(freeze_event: dict, current_public_pct: float | None = None) -> str:
    """
    Interpret a freeze event.

    Returns
    -------
    str: 'sharp_consensus' | 'low_interest' | 'unknown'
    """
    if not freeze_event.get('is_frozen'):
        return 'not_frozen'
    duration = freeze_event.get('freeze_duration_minutes', 0)
    if duration > 45:
        return 'sharp_consensus'  # Line has been steady a long time — sharp money agrees
    if current_public_pct is not None:
        if current_public_pct > 0.65:
            # Public heavily on one side but line not moving → sharp fading public
            return 'sharp_fade_public'
    return 'unknown'


def monitor_freezes(
    games_today_df: pd.DataFrame,
    odds_snapshots_dir: str,
    lookback_minutes: int = 90,
) -> list[dict]:
    """
    Check all today's games for line freezes.

    Parameters
    ----------
    games_today_df : DataFrame with columns [game_id, game_datetime]
    odds_snapshots_dir : path to snapshot CSVs
    lookback_minutes : how many minutes of snapshots to analyze

    Returns
    -------
    list of freeze dicts for games with frozen lines
    """
    if not os.path.exists(odds_snapshots_dir):
        return []

    # Load recent snapshots
    cutoff = datetime.datetime.utcnow() - datetime.timedelta(minutes=lookback_minutes)
    snap_files = sorted(glob.glob(os.path.join(odds_snapshots_dir, '*.csv')), reverse=True)

    dfs = []
    for f in snap_files[:20]:  # limit to last 20 files
        try:
            df = pd.read_csv(f)
            if 'snapshot_time' not in df.columns:
                continue
            df['snapshot_time'] = pd.to_datetime(df['snapshot_time'])
            df = df[df['snapshot_time'] >= pd.Timestamp(cutoff)]
            if not df.empty:
                dfs.append(df)
        except Exception:
            continue

    if not dfs:
        return []

    all_snapshots = pd.concat(dfs, ignore_index=True)
    freezes = []

    for _, game_row in games_today_df.iterrows():
        game_id = game_row.get('game_id', '')
        game_dt = game_row.get('game_datetime')

        # Only check within 90 min of first pitch
        if game_dt:
            try:
                gdt = pd.Timestamp(game_dt)
                now = pd.Timestamp(datetime.datetime.utcnow())
                mins_to_game = (gdt - now).total_seconds() / 60
                if mins_to_game < 0 or mins_to_game > 90:
                    continue
            except Exception:
                pass

        freeze_info = detect_freeze(game_id, all_snapshots)
        if freeze_info['is_frozen']:
            freeze_info['game_id'] = game_id
            freeze_info['interpretation'] = freeze_implies(freeze_info)
            freezes.append(freeze_info)

    return freezes
