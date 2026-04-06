"""
fetch_odds.py — Pull MLB moneyline, totals, and run line odds from The Odds API.
"""
import os
import json
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ODDS_API_KEY, normalize_team

ODDS_DIR = Path(__file__).resolve().parents[1] / "data" / "odds"
ODDS_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds"
HIST_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds-history"


def american_to_decimal(american_odds: int) -> float:
    """Convert American odds to decimal odds."""
    if american_odds >= 100:
        return (american_odds / 100) + 1.0
    else:
        return (100 / abs(american_odds)) + 1.0


def implied_probability(american_odds: int) -> float:
    """
    Convert American odds to implied probability with vig removed
    using the two-outcome no-vig formula.
    Note: for a single side we just return raw implied prob;
    vig removal requires both sides — see remove_vig().
    """
    if american_odds >= 100:
        return 100 / (american_odds + 100)
    else:
        return abs(american_odds) / (abs(american_odds) + 100)


def remove_vig(prob_home: float, prob_away: float) -> tuple:
    """Remove vig from a two-sided market. Returns (no_vig_home, no_vig_away)."""
    total = prob_home + prob_away
    return prob_home / total, prob_away / total


def _parse_odds_json(data: list) -> pd.DataFrame:
    """Parse raw Odds API JSON list into a flat DataFrame."""
    rows = []
    for game in data:
        game_id = game.get("id", "")
        commence_time = game.get("commence_time", "")
        home_team = normalize_team(game.get("home_team", ""))
        away_team = normalize_team(game.get("away_team", ""))

        for bookmaker in game.get("bookmakers", []):
            bm_key = bookmaker.get("key", "")
            for market in bookmaker.get("markets", []):
                mkt_key = market.get("key", "")
                for outcome in market.get("outcomes", []):
                    rows.append({
                        "game_id":       game_id,
                        "commence_time": commence_time,
                        "home_team":     home_team,
                        "away_team":     away_team,
                        "bookmaker":     bm_key,
                        "market":        mkt_key,
                        "outcome":       outcome.get("name", ""),
                        "price":         outcome.get("price", None),
                        "point":         outcome.get("point", None),
                    })
    return pd.DataFrame(rows)


def fetch_current_odds() -> pd.DataFrame:
    """Fetch today's live odds and save to data/odds/odds_live.csv."""
    if not ODDS_API_KEY or ODDS_API_KEY == "your_key_here":
        print("  No Odds API key set — skipping odds fetch.")
        return pd.DataFrame()

    params = {
        "apiKey":     ODDS_API_KEY,
        "regions":    "us",
        "markets":    "h2h,totals,spreads",
        "oddsFormat": "american",
    }
    try:
        resp = requests.get(BASE_URL, params=params, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"  Odds API error: {e}")
        return pd.DataFrame()

    data = resp.json()
    df = _parse_odds_json(data)
    if not df.empty:
        out = ODDS_DIR / "odds_live.csv"
        df.to_csv(out, index=False)
        print(f"  Saved {len(df)} odds rows → {out}")
    return df


def fetch_historical_odds(date_str: str) -> pd.DataFrame:
    """
    Fetch historical odds for a given date (YYYY-MM-DD).
    Saves to data/odds/odds_{date_str}.csv.
    """
    if not ODDS_API_KEY or ODDS_API_KEY == "your_key_here":
        print("  No Odds API key set — skipping historical odds fetch.")
        return pd.DataFrame()

    # Convert date to ISO 8601 for the API
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        iso_date = dt.strftime("%Y-%m-%dT00:00:00Z")
    except ValueError:
        iso_date = date_str

    params = {
        "apiKey":     ODDS_API_KEY,
        "regions":    "us",
        "markets":    "h2h,totals,spreads",
        "oddsFormat": "american",
        "date":       iso_date,
    }
    try:
        resp = requests.get(HIST_URL, params=params, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"  Historical odds API error: {e}")
        return pd.DataFrame()

    data = resp.json()
    if isinstance(data, dict) and "data" in data:
        data = data["data"]

    df = _parse_odds_json(data)
    if not df.empty:
        out = ODDS_DIR / f"odds_{date_str}.csv"
        df.to_csv(out, index=False)
        print(f"  Saved {len(df)} odds rows for {date_str} → {out}")
    return df


def load_live_odds() -> pd.DataFrame:
    """Load the most recently fetched live odds."""
    p = ODDS_DIR / "odds_live.csv"
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame()


def get_consensus_line(odds_df: pd.DataFrame, game_id: str, market: str) -> dict:
    """
    Return consensus (median) odds across bookmakers for a given game/market.
    Returns dict with outcome names as keys and median American odds as values.
    """
    if odds_df.empty:
        return {}
    sub = odds_df[(odds_df["game_id"] == game_id) & (odds_df["market"] == market)]
    if sub.empty:
        return {}
    result = {}
    for outcome, grp in sub.groupby("outcome"):
        result[outcome] = int(grp["price"].median())
    return result


if __name__ == "__main__":
    print("Fetching current odds...")
    df = fetch_current_odds()
    print(df.head())
