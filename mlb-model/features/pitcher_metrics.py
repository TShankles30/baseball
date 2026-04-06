"""
pitcher_metrics.py — SP and bullpen metric lookups and form calculations.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import normalize_team

# League-average fallback values
LEAGUE_AVG = {
    "xFIP":  4.20,
    "FIP":   4.20,
    "ERA":   4.30,
    "K%":    0.220,
    "BB%":   0.085,
    "BABIP": 0.300,
    "wRC+":  100.0,
    "wOBA":  0.320,
}


def _to_float(val, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def get_sp_metrics(pitcher_name: str, game_date, stats_df: pd.DataFrame) -> dict:
    """
    Look up a starter's season stats and compute weighted form score.
    Weighted xFIP = 40% season xFIP + 60% last-3-starts xFIP.
    Returns dict with xFIP_weighted, FIP, ERA, K%, BB%, BABIP.
    """
    if stats_df is None or stats_df.empty or not pitcher_name:
        return {
            "name":          pitcher_name,
            "xFIP_weighted": LEAGUE_AVG["xFIP"],
            "xFIP_season":   LEAGUE_AVG["xFIP"],
            "FIP":           LEAGUE_AVG["FIP"],
            "ERA":           LEAGUE_AVG["ERA"],
            "K%":            LEAGUE_AVG["K%"],
            "BB%":           LEAGUE_AVG["BB%"],
            "BABIP":         LEAGUE_AVG["BABIP"],
        }

    game_date = pd.to_datetime(game_date)
    df        = stats_df.copy()

    # Try to find by name
    name_mask = df["Name"].str.lower() == pitcher_name.lower() if "Name" in df.columns else pd.Series(False, index=df.index)

    # Filter to games before game_date if date info available
    if "game_date" in df.columns:
        df["game_date"] = pd.to_datetime(df["game_date"])
        df = df[df["game_date"] < game_date]

    pitcher_df = df[name_mask] if name_mask.any() else df.head(0)

    if pitcher_df.empty:
        return {
            "name":          pitcher_name,
            "xFIP_weighted": LEAGUE_AVG["xFIP"],
            "xFIP_season":   LEAGUE_AVG["xFIP"],
            "FIP":           LEAGUE_AVG["FIP"],
            "ERA":           LEAGUE_AVG["ERA"],
            "K%":            LEAGUE_AVG["K%"],
            "BB%":           LEAGUE_AVG["BB%"],
            "BABIP":         LEAGUE_AVG["BABIP"],
        }

    # Season-level stats (most recent row or aggregated)
    latest       = pitcher_df.iloc[-1]
    xfip_season  = _to_float(latest.get("xFIP", LEAGUE_AVG["xFIP"]), LEAGUE_AVG["xFIP"])
    fip_season   = _to_float(latest.get("FIP",  LEAGUE_AVG["FIP"]),  LEAGUE_AVG["FIP"])
    era_season   = _to_float(latest.get("ERA",  LEAGUE_AVG["ERA"]),  LEAGUE_AVG["ERA"])
    k_pct        = _to_float(latest.get("K%",   LEAGUE_AVG["K%"]),   LEAGUE_AVG["K%"])
    bb_pct       = _to_float(latest.get("BB%",  LEAGUE_AVG["BB%"]),  LEAGUE_AVG["BB%"])
    babip        = _to_float(latest.get("BABIP", LEAGUE_AVG["BABIP"]), LEAGUE_AVG["BABIP"])

    # Last-3-start xFIP (if date-indexed)
    if "game_date" in pitcher_df.columns:
        recent = pitcher_df.sort_values("game_date").tail(3)
        xfip_recent = recent["xFIP"].apply(lambda x: _to_float(x, LEAGUE_AVG["xFIP"])).mean()
    else:
        xfip_recent = xfip_season

    xfip_weighted = 0.40 * xfip_season + 0.60 * xfip_recent

    return {
        "name":          pitcher_name,
        "xFIP_weighted": round(xfip_weighted, 3),
        "xFIP_season":   round(xfip_season, 3),
        "FIP":           round(fip_season, 3),
        "ERA":           round(era_season, 3),
        "K%":            round(k_pct, 4),
        "BB%":           round(bb_pct, 4),
        "BABIP":         round(babip, 4),
    }


def get_bullpen_metrics(team: str, game_date, stats_df: pd.DataFrame) -> dict:
    """
    Compute team bullpen xFIP using 7-day rolling average of relief appearances.
    Returns dict with xFIP, K%, BB%.
    """
    if stats_df is None or stats_df.empty:
        return {
            "team":   team,
            "xFIP":   LEAGUE_AVG["xFIP"],
            "K%":     LEAGUE_AVG["K%"],
            "BB%":    LEAGUE_AVG["BB%"],
        }

    game_date = pd.to_datetime(game_date)
    cutoff    = game_date - timedelta(days=7)

    df = stats_df.copy()

    # Filter by team
    team_norm = normalize_team(team)
    if "Team" in df.columns:
        df = df[df["Team"].apply(normalize_team) == team_norm]
    elif "team" in df.columns:
        df = df[df["team"].apply(normalize_team) == team_norm]

    # Filter by date window
    if "game_date" in df.columns:
        df["game_date"] = pd.to_datetime(df["game_date"])
        df = df[(df["game_date"] >= cutoff) & (df["game_date"] < game_date)]

    # Filter to relief appearances (GS == 0 or GS is NaN)
    if "GS" in df.columns:
        df = df[df["GS"].fillna(0) == 0]

    if df.empty:
        return {
            "team":   team,
            "xFIP":   LEAGUE_AVG["xFIP"],
            "K%":     LEAGUE_AVG["K%"],
            "BB%":    LEAGUE_AVG["BB%"],
        }

    xfip_vals = df["xFIP"].dropna().apply(lambda x: _to_float(x, LEAGUE_AVG["xFIP"]))
    k_vals    = df["K%"].dropna().apply(lambda x: _to_float(x, LEAGUE_AVG["K%"]))
    bb_vals   = df["BB%"].dropna().apply(lambda x: _to_float(x, LEAGUE_AVG["BB%"]))

    return {
        "team":  team,
        "xFIP":  round(xfip_vals.mean() if len(xfip_vals) > 0 else LEAGUE_AVG["xFIP"], 3),
        "K%":    round(k_vals.mean()    if len(k_vals)    > 0 else LEAGUE_AVG["K%"],   4),
        "BB%":   round(bb_vals.mean()   if len(bb_vals)   > 0 else LEAGUE_AVG["BB%"],  4),
    }


def get_handedness_matchup(batting_team_stats: pd.Series, sp_hand: str) -> float:
    """
    Return wRC+ for the batting team against the starter's handedness.
    sp_hand: 'L' or 'R'
    batting_team_stats: row from team batting DataFrame with vL/vR wRC+ if available.
    Falls back to overall wRC+.
    """
    if batting_team_stats is None or (isinstance(batting_team_stats, pd.Series) and batting_team_stats.empty):
        return LEAGUE_AVG["wRC+"]

    hand_key = f"wRC+_vs_{sp_hand}"

    if isinstance(batting_team_stats, pd.Series):
        if hand_key in batting_team_stats.index:
            val = _to_float(batting_team_stats[hand_key], LEAGUE_AVG["wRC+"])
            return val
        if "wRC+" in batting_team_stats.index:
            return _to_float(batting_team_stats["wRC+"], LEAGUE_AVG["wRC+"])

    return LEAGUE_AVG["wRC+"]
