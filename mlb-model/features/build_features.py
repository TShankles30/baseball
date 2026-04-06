"""
build_features.py — Master feature builder for MLB betting model.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import normalize_team, ROLLING_DAYS
from features.bill_james import pythagorean_win_pct
from features.pitcher_metrics import (
    get_sp_metrics, get_bullpen_metrics, get_handedness_matchup, LEAGUE_AVG
)
from features.matchup import get_rest_days, is_back_to_back, get_recent_run_totals
from pipeline.fetch_weather import get_weather_for_games, STADIUM_COORDS, fetch_game_weather

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _get_team_batting_row(team: str, season: int, batting_df: pd.DataFrame) -> pd.Series:
    """Retrieve team batting stats row, or return league-average Series."""
    defaults = pd.Series({
        "wOBA": 0.320, "wRC+": 100.0, "ISO": 0.160,
        "BABIP": 0.300, "K%": 0.220, "BB%": 0.085,
        "OBP": 0.320, "SLG": 0.415,
    })
    if batting_df is None or batting_df.empty:
        return defaults

    team_norm = normalize_team(team)
    mask = batting_df["Team"].apply(normalize_team) == team_norm
    if "season" in batting_df.columns:
        mask = mask & (batting_df["season"] == season)

    rows = batting_df[mask]
    return rows.iloc[-1] if not rows.empty else defaults


def _get_team_pitching_row(team: str, season: int, pitching_df: pd.DataFrame) -> pd.Series:
    """Retrieve team pitching stats row, or return league-average Series."""
    defaults = pd.Series({
        "ERA": 4.30, "FIP": 4.20, "xFIP": 4.20,
        "K%": 0.220, "BB%": 0.085, "HR/FB": 0.105,
        "BABIP": 0.300, "LOB%": 0.720,
    })
    if pitching_df is None or pitching_df.empty:
        return defaults

    team_norm = normalize_team(team)
    mask = pitching_df["Team"].apply(normalize_team) == team_norm
    if "season" in pitching_df.columns:
        mask = mask & (pitching_df["season"] == season)

    rows = pitching_df[mask]
    return rows.iloc[-1] if not rows.empty else defaults


def build_game_features(
    game_date,
    home_team: str,
    away_team: str,
    home_sp:   str = "",
    away_sp:   str = "",
    games_df:  pd.DataFrame = None,
    batting_df: pd.DataFrame = None,
    pitching_df: pd.DataFrame = None,
    pitcher_df:  pd.DataFrame = None,
    fetch_weather: bool = False,
) -> pd.DataFrame:
    """
    Build a single-row feature DataFrame for one game.
    Returns a DataFrame with all model input features.
    """
    game_date  = pd.to_datetime(game_date)
    season     = game_date.year
    home_norm  = normalize_team(home_team)
    away_norm  = normalize_team(away_team)

    # ── Rolling run data (Pythagorean win %) ────────────────────────────────
    home_runs  = get_recent_run_totals(home_norm, game_date, games_df, window=ROLLING_DAYS)
    away_runs  = get_recent_run_totals(away_norm, game_date, games_df, window=ROLLING_DAYS)

    home_pyth = pythagorean_win_pct(home_runs["runs_scored_avg"], home_runs["runs_allowed_avg"])
    away_pyth = pythagorean_win_pct(away_runs["runs_scored_avg"], away_runs["runs_allowed_avg"])

    # ── Batting stats ────────────────────────────────────────────────────────
    home_bat   = _get_team_batting_row(home_norm, season, batting_df)
    away_bat   = _get_team_batting_row(away_norm, season, batting_df)

    home_wrc   = float(home_bat.get("wRC+", LEAGUE_AVG["wRC+"]))
    away_wrc   = float(away_bat.get("wRC+", LEAGUE_AVG["wRC+"]))

    # ── SP metrics ───────────────────────────────────────────────────────────
    home_sp_m  = get_sp_metrics(home_sp, game_date, pitcher_df)
    away_sp_m  = get_sp_metrics(away_sp, game_date, pitcher_df)

    # ── Bullpen metrics ──────────────────────────────────────────────────────
    home_bp    = get_bullpen_metrics(home_norm, game_date, pitcher_df)
    away_bp    = get_bullpen_metrics(away_norm, game_date, pitcher_df)

    # ── ISO / BABIP luck ─────────────────────────────────────────────────────
    home_iso   = float(home_bat.get("ISO",   0.160))
    away_iso   = float(away_bat.get("ISO",   0.160))
    home_babip = float(home_bat.get("BABIP", 0.300))
    away_babip = float(away_bat.get("BABIP", 0.300))

    # ── Rest / travel ────────────────────────────────────────────────────────
    home_rest  = get_rest_days(home_norm, game_date, games_df)
    away_rest  = get_rest_days(away_norm, game_date, games_df)
    home_b2b   = int(home_rest == 1)
    away_b2b   = int(away_rest == 1)

    # ── Weather ──────────────────────────────────────────────────────────────
    if fetch_weather:
        coords = STADIUM_COORDS.get(home_norm)
        if coords:
            game_dt = game_date.to_pydatetime().replace(hour=19, minute=0)
            wx = fetch_game_weather(coords[0], coords[1], game_dt)
        else:
            wx = {"temperature_f": 72.0, "wind_speed_mph": 5.0,
                  "wind_direction_deg": 180.0, "precipitation_prob": 0.0}
    else:
        wx = {"temperature_f": 72.0, "wind_speed_mph": 5.0,
              "wind_direction_deg": 180.0, "precipitation_prob": 0.0}

    wind_dir  = wx["wind_direction_deg"]
    wind_out  = int((wind_dir >= 315) or (wind_dir <= 45))

    # ── Assemble features ────────────────────────────────────────────────────
    features = {
        # Pythagorean
        "home_pyth_win_pct":       round(home_pyth, 4),
        "away_pyth_win_pct":       round(away_pyth, 4),
        "pyth_diff":               round(home_pyth - away_pyth, 4),
        # wRC+
        "home_wrc_plus_vs_hand":   round(home_wrc, 2),
        "away_wrc_plus_vs_hand":   round(away_wrc, 2),
        "wrc_matchup_diff":        round(home_wrc - away_wrc, 2),
        # SP xFIP
        "home_sp_xfip_weighted":   home_sp_m["xFIP_weighted"],
        "away_sp_xfip_weighted":   away_sp_m["xFIP_weighted"],
        "sp_xfip_diff":            round(away_sp_m["xFIP_weighted"] - home_sp_m["xFIP_weighted"], 3),
        # Bullpen
        "home_bullpen_xfip":       home_bp["xFIP"],
        "away_bullpen_xfip":       away_bp["xFIP"],
        "bullpen_diff":            round(away_bp["xFIP"] - home_bp["xFIP"], 3),
        # ISO / BABIP luck
        "home_team_iso":           round(home_iso, 4),
        "away_team_iso":           round(away_iso, 4),
        "home_babip_luck":         round(home_babip - 0.300, 4),
        "away_babip_luck":         round(away_babip - 0.300, 4),
        # Rest
        "rest_days_home":          home_rest,
        "rest_days_away":          away_rest,
        "is_home_back_to_back":    home_b2b,
        "is_away_back_to_back":    away_b2b,
        # Weather
        "temperature_f":           wx["temperature_f"],
        "wind_speed_mph":          wx["wind_speed_mph"],
        "wind_direction_deg":      wx["wind_direction_deg"],
        "precipitation_prob":      wx["precipitation_prob"],
        "wind_out":                wind_out,
        # Metadata (not used as model inputs)
        "game_date":               game_date,
        "home_team":               home_norm,
        "away_team":               away_norm,
        "home_sp":                 home_sp,
        "away_sp":                 away_sp,
    }

    return pd.DataFrame([features])


# Feature columns used by models (excluding metadata)
FEATURE_COLS = [
    "home_pyth_win_pct", "away_pyth_win_pct", "pyth_diff",
    "home_wrc_plus_vs_hand", "away_wrc_plus_vs_hand", "wrc_matchup_diff",
    "home_sp_xfip_weighted", "away_sp_xfip_weighted", "sp_xfip_diff",
    "home_bullpen_xfip", "away_bullpen_xfip", "bullpen_diff",
    "home_team_iso", "away_team_iso",
    "home_babip_luck", "away_babip_luck",
    "rest_days_home", "rest_days_away",
    "is_home_back_to_back", "is_away_back_to_back",
    "temperature_f", "wind_speed_mph", "wind_direction_deg",
    "precipitation_prob", "wind_out",
]


def build_all_features(
    games_df: pd.DataFrame,
    batting_df: pd.DataFrame = None,
    pitching_df: pd.DataFrame = None,
    pitcher_df:  pd.DataFrame = None,
    fetch_wx: bool = False,
) -> pd.DataFrame:
    """
    Build features for every game in games_df.
    Saves result to data/processed/features.csv.
    """
    if games_df is None or games_df.empty:
        return pd.DataFrame()

    rows = []
    total = len(games_df)

    for i, (_, row) in enumerate(games_df.iterrows()):
        if i % 500 == 0:
            print(f"  Building features: {i}/{total}")

        feat = build_game_features(
            game_date   = row["game_date"],
            home_team   = str(row.get("home_team", "")),
            away_team   = str(row.get("away_team", "")),
            home_sp     = str(row.get("home_sp", "")),
            away_sp     = str(row.get("away_sp", "")),
            games_df    = games_df,
            batting_df  = batting_df,
            pitching_df = pitching_df,
            pitcher_df  = pitcher_df,
            fetch_weather = fetch_wx,
        )

        # Add outcome columns for training
        if "home_win" in row:
            feat["home_win"] = int(row["home_win"])
        if "total_runs" in row:
            feat["total_runs"] = float(row["total_runs"])
        if "home_score" in row and "away_score" in row:
            feat["home_covers_rl"] = int(
                float(row.get("home_score", 0)) - float(row.get("away_score", 0)) >= 1.5
            )

        rows.append(feat)

    result = pd.concat(rows, ignore_index=True)
    out    = PROCESSED_DIR / "features.csv"
    result.to_csv(out, index=False)
    print(f"  Saved {len(result)} feature rows → {out}")
    return result
