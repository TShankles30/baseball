"""
fetch_games.py — Pull MLB schedule and game results using pybaseball.
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SEASONS, ALL_TEAMS, normalize_team

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def fetch_season_games(year: int) -> pd.DataFrame:
    """
    Pull full season game logs for all 30 teams, deduplicate, and return
    a cleaned DataFrame with standardized columns.
    """
    try:
        from pybaseball import schedule_and_record
    except ImportError:
        raise ImportError("pybaseball is required: pip install pybaseball")

    all_games = []
    for team in ALL_TEAMS:
        try:
            df = schedule_and_record(year, team)
            if df is None or df.empty:
                continue
            df["_team"] = team
            all_games.append(df)
        except Exception as e:
            print(f"  Warning: could not fetch {team} {year}: {e}")
            continue

    if not all_games:
        print(f"  No game data found for {year}")
        return pd.DataFrame()

    raw = pd.concat(all_games, ignore_index=True)

    # pybaseball schedule_and_record columns vary by version; handle flexibly
    col_map = {
        "Date": "game_date_raw",
        "Tm":   "home_team_raw",
        "Opp":  "away_team_raw",
        "R":    "home_score_raw",
        "RA":   "away_score_raw",
        "W/L":  "result",
    }

    # Rename columns that exist
    rename = {k: v for k, v in col_map.items() if k in raw.columns}
    raw = raw.rename(columns=rename)

    # Parse game date
    def parse_date(d):
        try:
            return pd.to_datetime(f"{d} {year}", format="%b %d %Y")
        except Exception:
            try:
                return pd.to_datetime(d)
            except Exception:
                return pd.NaT

    if "game_date_raw" in raw.columns:
        raw["game_date"] = raw["game_date_raw"].apply(
            lambda x: parse_date(str(x).split("(")[0].strip()) if pd.notna(x) else pd.NaT
        )
    else:
        raw["game_date"] = pd.NaT

    # Only keep completed games (have a score)
    for col in ["home_score_raw", "away_score_raw"]:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw = raw.dropna(subset=["game_date"])

    # Normalize team names
    raw["home_team"] = raw.get("home_team_raw", raw.get("_team", "")).apply(normalize_team)
    raw["away_team"] = raw.get("away_team_raw", "").apply(normalize_team)

    # Handle home/away from 'H/A' column if present
    if "H/A" in raw.columns:
        # '@' means away game for the team column
        is_away = raw["H/A"].astype(str).str.strip() == "@"
        # Swap when it's recorded as an away game
        home_score = raw.get("home_score_raw", pd.Series(dtype=float))
        away_score = raw.get("away_score_raw", pd.Series(dtype=float))
        raw["home_score"] = np.where(is_away, away_score, home_score)
        raw["away_score"] = np.where(is_away, home_score, away_score)
        tmp_home = raw["home_team"].copy()
        tmp_away = raw["away_team"].copy()
        raw["home_team"] = np.where(is_away, tmp_away, tmp_home)
        raw["away_team"] = np.where(is_away, tmp_home, tmp_away)
    else:
        raw["home_score"] = raw.get("home_score_raw", np.nan)
        raw["away_score"] = raw.get("away_score_raw", np.nan)

    raw["home_score"] = pd.to_numeric(raw["home_score"], errors="coerce")
    raw["away_score"] = pd.to_numeric(raw["away_score"], errors="coerce")

    raw = raw.dropna(subset=["home_score", "away_score"])

    # Deduplicate: same game_date + home_team + away_team
    raw = raw.drop_duplicates(subset=["game_date", "home_team", "away_team"])

    # Build clean output
    games = pd.DataFrame()
    games["game_date"]    = raw["game_date"]
    games["home_team"]    = raw["home_team"]
    games["away_team"]    = raw["away_team"]
    games["home_score"]   = raw["home_score"].astype(int)
    games["away_score"]   = raw["away_score"].astype(int)
    games["winner"]       = np.where(
        games["home_score"] > games["away_score"],
        games["home_team"],
        games["away_team"],
    )
    games["total_runs"]   = games["home_score"] + games["away_score"]
    games["home_win"]     = (games["home_score"] > games["away_score"]).astype(int)
    # F5 scores: placeholder — filled from play-by-play later
    games["f5_home_score"] = None
    games["f5_away_score"] = None

    games = games.sort_values("game_date").reset_index(drop=True)
    return games


def fetch_all_seasons():
    """Loop SEASONS, fetch games, save each year to data/raw/games_{year}.csv."""
    for year in SEASONS:
        out_path = RAW_DIR / f"games_{year}.csv"
        if out_path.exists():
            print(f"  {year}: already exists, skipping (delete to re-fetch)")
            continue
        print(f"  Fetching games for {year}...")
        df = fetch_season_games(year)
        if df.empty:
            print(f"  {year}: no data returned")
            continue
        df.to_csv(out_path, index=False)
        print(f"  {year}: saved {len(df)} games → {out_path}")


def load_games() -> pd.DataFrame:
    """Load and concatenate all saved season CSVs into one DataFrame."""
    frames = []
    for year in SEASONS:
        path = RAW_DIR / f"games_{year}.csv"
        if path.exists():
            df = pd.read_csv(path, parse_dates=["game_date"])
            df["season"] = year
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values("game_date").reset_index(drop=True)


if __name__ == "__main__":
    print("Fetching all seasons...")
    fetch_all_seasons()
    games = load_games()
    print(f"Total games loaded: {len(games)}")
    print(games.head())
