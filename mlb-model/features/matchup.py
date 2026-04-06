"""
matchup.py — Head-to-head and rest-day matchup feature utilities.
"""
import pandas as pd
import numpy as np
from datetime import timedelta

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import normalize_team


def get_rest_days(team: str, game_date, games_df: pd.DataFrame) -> int:
    """
    Returns the number of days since the team's last game.
    Returns 3 (default assumption) if no prior game found.
    """
    if games_df is None or games_df.empty:
        return 3

    game_date = pd.to_datetime(game_date)
    team_norm = normalize_team(team)

    games_df = games_df.copy()
    games_df["game_date"] = pd.to_datetime(games_df["game_date"])

    # Games where this team played (home or away) before this date
    mask = (
        (
            games_df["home_team"].apply(normalize_team) == team_norm
        ) | (
            games_df["away_team"].apply(normalize_team) == team_norm
        )
    ) & (games_df["game_date"] < game_date)

    prior = games_df[mask]
    if prior.empty:
        return 3

    last_game = prior["game_date"].max()
    delta = (game_date - last_game).days
    return int(delta)


def is_back_to_back(team: str, game_date, games_df: pd.DataFrame) -> bool:
    """Returns True if team played yesterday."""
    return get_rest_days(team, game_date, games_df) == 1


def get_recent_run_totals(team: str, game_date, games_df: pd.DataFrame,
                          window: int = 10) -> dict:
    """
    Returns recent offensive/defensive run stats for a team over last N games.
    """
    if games_df is None or games_df.empty:
        return {"runs_scored_avg": 4.5, "runs_allowed_avg": 4.5}

    game_date = pd.to_datetime(game_date)
    team_norm = normalize_team(team)

    games_df = games_df.copy()
    games_df["game_date"] = pd.to_datetime(games_df["game_date"])

    # Games before this date
    prior = games_df[games_df["game_date"] < game_date].tail(window * 2)

    home_games = prior[prior["home_team"].apply(normalize_team) == team_norm].tail(window)
    away_games = prior[prior["away_team"].apply(normalize_team) == team_norm].tail(window)

    scored = []
    allowed = []

    for _, row in home_games.iterrows():
        if pd.notna(row.get("home_score")):
            scored.append(float(row["home_score"]))
            allowed.append(float(row.get("away_score", 4.5)))

    for _, row in away_games.iterrows():
        if pd.notna(row.get("away_score")):
            scored.append(float(row["away_score"]))
            allowed.append(float(row.get("home_score", 4.5)))

    return {
        "runs_scored_avg":  np.mean(scored)  if scored  else 4.5,
        "runs_allowed_avg": np.mean(allowed) if allowed else 4.5,
    }
