"""
market/steam_detector.py
Steam move detection – identifies significant sharp-money line moves.
"""
from __future__ import annotations

import glob
import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import STEAM_MOVE_THRESHOLD
from market.line_shopping import american_to_decimal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core detection helpers
# ---------------------------------------------------------------------------

def is_steam_move(
    prev_price: float,
    curr_price: float,
    threshold: float = STEAM_MOVE_THRESHOLD,
) -> bool:
    """
    Return True if the line moved by at least `threshold` points in
    American-odds space (after converting to decimal for direction check).

    A steam move is defined as:
      - The line moved in a single direction by >= threshold American-odds pts
      - Movement on the favorite side (negative American) is amplified

    Parameters
    ----------
    prev_price : float  – previous American odds
    curr_price : float  – current American odds
    threshold  : float  – minimum move in American-odds points

    Returns
    -------
    bool
    """
    try:
        prev_dec = american_to_decimal(prev_price)
        curr_dec = american_to_decimal(curr_price)
    except ValueError:
        return False

    # Convert the threshold to decimal space relative to prev price
    # We measure raw American-odds movement magnitude
    move = abs(curr_price - prev_price)

    # Direction: if decimal odds dropped (line shortened) that's a steam move
    # toward that side; we flag both directions
    if move >= threshold:
        return True

    # Additional heuristic: large percentage move in implied prob
    prev_ip = 1.0 / prev_dec
    curr_ip = 1.0 / curr_dec
    ip_shift = abs(curr_ip - prev_ip)
    if ip_shift >= 0.02:  # 2 percentage point shift in implied prob
        return True

    return False


def _direction(prev_price: float, curr_price: float) -> str:
    """Returns 'shortening' if odds dropped (more likely winner), else 'lengthening'."""
    try:
        prev_dec = american_to_decimal(prev_price)
        curr_dec = american_to_decimal(curr_price)
    except ValueError:
        return "unknown"
    return "shortening" if curr_dec < prev_dec else "lengthening"


# ---------------------------------------------------------------------------
# Main detection functions
# ---------------------------------------------------------------------------

def detect_steam(
    prev_odds_df: pd.DataFrame,
    current_odds_df: pd.DataFrame,
    threshold: float = STEAM_MOVE_THRESHOLD,
) -> pd.DataFrame:
    """
    Compare two odds snapshots and return rows where a steam move occurred.

    Parameters
    ----------
    prev_odds_df    : pd.DataFrame  – columns: game_id, bet_type, book, odds
    current_odds_df : pd.DataFrame  – same schema, more recent snapshot
    threshold       : float         – American-odds movement threshold

    Returns
    -------
    pd.DataFrame with columns:
        game_id, bet_type, book, prev_odds, curr_odds, move_pts,
        direction, is_steam, detected_at
    """
    required = {"game_id", "bet_type", "book", "odds"}
    for df, name in [(prev_odds_df, "prev_odds_df"), (current_odds_df, "current_odds_df")]:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {missing}")

    merged = prev_odds_df.merge(
        current_odds_df,
        on=["game_id", "bet_type", "book"],
        suffixes=("_prev", "_curr"),
        how="inner",
    )

    if merged.empty:
        return pd.DataFrame(
            columns=[
                "game_id", "bet_type", "book", "prev_odds", "curr_odds",
                "move_pts", "direction", "is_steam", "detected_at",
            ]
        )

    merged["prev_odds"] = merged["odds_prev"]
    merged["curr_odds"] = merged["odds_curr"]
    merged["move_pts"] = merged["curr_odds"] - merged["prev_odds"]
    merged["direction"] = merged.apply(
        lambda r: _direction(r["prev_odds"], r["curr_odds"]), axis=1
    )
    merged["is_steam"] = merged.apply(
        lambda r: is_steam_move(r["prev_odds"], r["curr_odds"], threshold), axis=1
    )
    merged["detected_at"] = datetime.now(timezone.utc).isoformat()

    result = merged[
        [
            "game_id", "bet_type", "book", "prev_odds", "curr_odds",
            "move_pts", "direction", "is_steam", "detected_at",
        ]
    ].copy()

    steam_only = result[result["is_steam"]].reset_index(drop=True)
    logger.info("detect_steam: found %d steam moves", len(steam_only))
    return steam_only


# ---------------------------------------------------------------------------
# Snapshot-based reporting
# ---------------------------------------------------------------------------

def _load_snapshot(path: str) -> pd.DataFrame:
    """Load a JSON odds snapshot into a DataFrame."""
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, list):
        return pd.DataFrame(data)
    if isinstance(data, dict) and "odds" in data:
        return pd.DataFrame(data["odds"])
    raise ValueError(f"Unrecognized snapshot format in {path}")


def steam_report(snapshots_dir: str) -> pd.DataFrame:
    """
    Scan all snapshot files in `snapshots_dir` (sorted by filename/mtime)
    and compile a historical steam-move report.

    Snapshot files must be JSON with rows: game_id, bet_type, book, odds.
    Files are expected to be named with a timestamp prefix so alphabetical
    sort gives chronological order.

    Parameters
    ----------
    snapshots_dir : str  – directory containing odds snapshot JSON files

    Returns
    -------
    pd.DataFrame of all detected steam moves across all adjacent snapshots.
    """
    pattern = os.path.join(snapshots_dir, "*.json")
    files = sorted(glob.glob(pattern))

    if len(files) < 2:
        logger.warning("steam_report: fewer than 2 snapshot files found in %s", snapshots_dir)
        return pd.DataFrame()

    all_moves: List[pd.DataFrame] = []
    for i in range(len(files) - 1):
        try:
            prev_df = _load_snapshot(files[i])
            curr_df = _load_snapshot(files[i + 1])
            moves = detect_steam(prev_df, curr_df)
            if not moves.empty:
                moves["prev_snapshot"] = os.path.basename(files[i])
                moves["curr_snapshot"] = os.path.basename(files[i + 1])
                all_moves.append(moves)
        except Exception as exc:
            logger.error(
                "steam_report: error comparing %s -> %s: %s",
                files[i], files[i + 1], exc,
            )

    if not all_moves:
        return pd.DataFrame()

    return pd.concat(all_moves, ignore_index=True)


# ---------------------------------------------------------------------------
# Active alerts for a specific game
# ---------------------------------------------------------------------------

def get_steam_alerts(
    game_id: str,
    odds_df: pd.DataFrame,
    prev_odds_df: Optional[pd.DataFrame] = None,
) -> List[Dict]:
    """
    Return active steam-move alerts for a specific game.

    If `prev_odds_df` is provided, compare against it.  Otherwise the
    function looks for a 'snapshot_time' column and uses the earliest
    vs latest rows per (bet_type, book) pair within `odds_df`.

    Parameters
    ----------
    game_id     : str
    odds_df     : pd.DataFrame  – columns: game_id, bet_type, book, odds[, snapshot_time]
    prev_odds_df: pd.DataFrame  – optional previous snapshot

    Returns
    -------
    List of dicts, one per steam move detected for this game.
    """
    game_odds = odds_df[odds_df["game_id"] == game_id].copy()
    if game_odds.empty:
        return []

    if prev_odds_df is not None:
        prev_game = prev_odds_df[prev_odds_df["game_id"] == game_id].copy()
        moves = detect_steam(prev_game, game_odds)
    elif "snapshot_time" in game_odds.columns:
        game_odds = game_odds.sort_values("snapshot_time")
        times = game_odds["snapshot_time"].unique()
        if len(times) < 2:
            return []
        prev_game = game_odds[game_odds["snapshot_time"] == times[0]]
        curr_game = game_odds[game_odds["snapshot_time"] == times[-1]]
        moves = detect_steam(prev_game, curr_game)
    else:
        logger.warning("get_steam_alerts: cannot determine prev/curr without snapshot_time or prev_odds_df")
        return []

    alerts = []
    for _, row in moves.iterrows():
        alerts.append(
            {
                "game_id": row["game_id"],
                "bet_type": row["bet_type"],
                "book": row["book"],
                "prev_odds": row["prev_odds"],
                "curr_odds": row["curr_odds"],
                "move_pts": row["move_pts"],
                "direction": row["direction"],
                "detected_at": row["detected_at"],
                "alert_type": "steam_move",
            }
        )
    return alerts
