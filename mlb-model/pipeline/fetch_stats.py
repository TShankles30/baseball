"""
fetch_stats.py — Pull team batting, pitching, and pitcher game logs via pybaseball.
"""
import pandas as pd
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SEASONS, normalize_team

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

BATTING_COLS = [
    "Team", "G", "PA", "wOBA", "wRC+", "ISO", "BABIP",
    "K%", "BB%", "OBP", "SLG",
]
PITCHING_COLS = [
    "Team", "G", "ERA", "FIP", "xFIP", "K%", "BB%",
    "HR/FB", "BABIP", "LOB%",
]
PITCHER_LOG_COLS = [
    "Name", "IDfg", "G", "GS", "IP", "ERA", "FIP", "xFIP",
    "K%", "BB%", "BABIP", "HR/FB",
]


def _keep_cols(df: pd.DataFrame, desired: list) -> pd.DataFrame:
    """Return df with only columns that exist from the desired list."""
    present = [c for c in desired if c in df.columns]
    return df[present].copy()


def fetch_team_batting(year: int) -> pd.DataFrame:
    """Fetch team batting stats for a season and save to CSV."""
    try:
        from pybaseball import team_batting
    except ImportError:
        raise ImportError("pybaseball is required")

    out_path = RAW_DIR / f"team_batting_{year}.csv"
    if out_path.exists():
        return pd.read_csv(out_path)

    try:
        df = team_batting(year)
    except Exception as e:
        print(f"  Warning: team_batting({year}) failed: {e}")
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    if "Team" in df.columns:
        df["Team"] = df["Team"].apply(normalize_team)

    df = _keep_cols(df, BATTING_COLS)
    df["season"] = year
    df.to_csv(out_path, index=False)
    return df


def fetch_team_pitching(year: int) -> pd.DataFrame:
    """Fetch team pitching stats for a season and save to CSV."""
    try:
        from pybaseball import team_pitching
    except ImportError:
        raise ImportError("pybaseball is required")

    out_path = RAW_DIR / f"team_pitching_{year}.csv"
    if out_path.exists():
        return pd.read_csv(out_path)

    try:
        df = team_pitching(year)
    except Exception as e:
        print(f"  Warning: team_pitching({year}) failed: {e}")
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    if "Team" in df.columns:
        df["Team"] = df["Team"].apply(normalize_team)

    df = _keep_cols(df, PITCHING_COLS)
    df["season"] = year
    df.to_csv(out_path, index=False)
    return df


def fetch_pitcher_logs(year: int) -> pd.DataFrame:
    """Fetch individual pitcher season stats and save to CSV."""
    try:
        from pybaseball import pitching_stats
    except ImportError:
        raise ImportError("pybaseball is required")

    out_path = RAW_DIR / f"pitcher_logs_{year}.csv"
    if out_path.exists():
        return pd.read_csv(out_path)

    try:
        df = pitching_stats(year, qual=0)
    except Exception as e:
        print(f"  Warning: pitching_stats({year}) failed: {e}")
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    df = _keep_cols(df, PITCHER_LOG_COLS)
    df["season"] = year
    df.to_csv(out_path, index=False)
    return df


def compute_rolling_stats(df: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """
    Compute rolling window averages for all numeric columns grouped by team.
    Expects a 'game_date' column and a 'Team' or 'team' column.
    """
    team_col = "Team" if "Team" in df.columns else "team"
    if "game_date" not in df.columns or team_col not in df.columns:
        return df

    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["game_date", team_col])

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    rolled = (
        df.groupby(team_col)[numeric_cols]
        .transform(lambda x: x.rolling(window, min_periods=1).mean())
    )
    rolled.columns = [f"{c}_rolling{window}" for c in rolled.columns]

    return pd.concat([df, rolled], axis=1)


def fetch_all_seasons():
    """Run all stat fetches for each year in SEASONS."""
    for year in SEASONS:
        print(f"  Fetching stats for {year}...")
        fetch_team_batting(year)
        fetch_team_pitching(year)
        fetch_pitcher_logs(year)
    print("  Done fetching stats.")


def load_team_batting() -> pd.DataFrame:
    frames = []
    for year in SEASONS:
        p = RAW_DIR / f"team_batting_{year}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_team_pitching() -> pd.DataFrame:
    frames = []
    for year in SEASONS:
        p = RAW_DIR / f"team_pitching_{year}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_pitcher_logs() -> pd.DataFrame:
    frames = []
    for year in SEASONS:
        p = RAW_DIR / f"pitcher_logs_{year}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


if __name__ == "__main__":
    fetch_all_seasons()
