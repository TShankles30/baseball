"""
fetch_weather.py — Fetch game-time weather via Open-Meteo (free, no API key).
"""
import requests
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import normalize_team

# Stadium coordinates for all 30 MLB teams (lat, lon)
STADIUM_COORDS = {
    "ARI": (33.4453, -112.0667),   # Chase Field, Phoenix
    "ATL": (33.8908, -84.4681),    # Truist Park, Atlanta
    "BAL": (39.2838, -76.6218),    # Camden Yards, Baltimore
    "BOS": (42.3467, -71.0972),    # Fenway Park, Boston
    "CHC": (41.9484, -87.6553),    # Wrigley Field, Chicago
    "CHW": (41.8300, -87.6338),    # Guaranteed Rate Field, Chicago
    "CIN": (39.0975, -84.5080),    # Great American Ball Park, Cincinnati
    "CLE": (41.4962, -81.6852),    # Progressive Field, Cleveland
    "COL": (39.7560, -104.9942),   # Coors Field, Denver
    "DET": (42.3390, -83.0485),    # Comerica Park, Detroit
    "HOU": (29.7573, -95.3555),    # Minute Maid Park, Houston
    "KC":  (39.0517, -94.4803),    # Kauffman Stadium, Kansas City
    "LAA": (33.8003, -117.8827),   # Angel Stadium, Anaheim
    "LAD": (34.0739, -118.2400),   # Dodger Stadium, Los Angeles
    "MIA": (25.7781, -80.2197),    # LoanDepot Park, Miami
    "MIL": (43.0280, -87.9712),    # American Family Field, Milwaukee
    "MIN": (44.9817, -93.2776),    # Target Field, Minneapolis
    "NYM": (40.7571, -73.8458),    # Citi Field, New York
    "NYY": (40.8296, -73.9262),    # Yankee Stadium, New York
    "OAK": (37.7516, -122.2005),   # Oakland Coliseum, Oakland
    "PHI": (39.9061, -75.1665),    # Citizens Bank Park, Philadelphia
    "PIT": (40.4469, -80.0057),    # PNC Park, Pittsburgh
    "SD":  (32.7076, -117.1570),   # Petco Park, San Diego
    "SEA": (47.5913, -122.3320),   # T-Mobile Park, Seattle
    "SF":  (37.7786, -122.3893),   # Oracle Park, San Francisco
    "STL": (38.6226, -90.1928),    # Busch Stadium, St. Louis
    "TB":  (27.7682, -82.6534),    # Tropicana Field, St. Petersburg
    "TEX": (32.7473, -97.0832),    # Globe Life Field, Arlington
    "TOR": (43.6414, -79.3894),    # Rogers Centre, Toronto
    "WSH": (38.8730, -77.0074),    # Nationals Park, Washington
}


def fetch_game_weather(lat: float, lon: float, game_datetime: datetime) -> dict:
    """
    Fetch hourly weather forecast from Open-Meteo for the given location/time.
    Returns dict with temperature_f, wind_speed_mph, wind_direction_deg, precipitation_prob.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    date_str = game_datetime.strftime("%Y-%m-%d")

    params = {
        "latitude":           lat,
        "longitude":          lon,
        "hourly":             "temperature_2m,wind_speed_10m,wind_direction_10m,precipitation_probability",
        "temperature_unit":   "fahrenheit",
        "wind_speed_unit":    "mph",
        "timezone":           "auto",
        "start_date":         date_str,
        "end_date":           date_str,
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"  Weather fetch failed ({lat},{lon},{date_str}): {e}")
        return _default_weather()

    hourly = data.get("hourly", {})
    times  = hourly.get("time", [])
    temps  = hourly.get("temperature_2m", [])
    winds  = hourly.get("wind_speed_10m", [])
    dirs   = hourly.get("wind_direction_10m", [])
    precip = hourly.get("precipitation_probability", [])

    # Find the closest hour to game time
    game_hour = game_datetime.hour
    best_idx  = 0
    best_diff = 999
    for i, t in enumerate(times):
        try:
            h = int(t.split("T")[1].split(":")[0])
            diff = abs(h - game_hour)
            if diff < best_diff:
                best_diff = diff
                best_idx = i
        except Exception:
            continue

    def safe_get(lst, idx, default=0.0):
        try:
            val = lst[idx]
            return float(val) if val is not None else default
        except (IndexError, TypeError):
            return default

    return {
        "temperature_f":       safe_get(temps, best_idx, 72.0),
        "wind_speed_mph":      safe_get(winds, best_idx, 5.0),
        "wind_direction_deg":  safe_get(dirs,  best_idx, 180.0),
        "precipitation_prob":  safe_get(precip, best_idx, 0.0),
    }


def _default_weather() -> dict:
    """Return neutral fallback weather values."""
    return {
        "temperature_f":      72.0,
        "wind_speed_mph":      5.0,
        "wind_direction_deg": 180.0,
        "precipitation_prob":   0.0,
    }


def get_weather_for_games(games_df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a games DataFrame with game_date and home_team columns.
    Fetches weather for each game and merges back as new columns.
    """
    if games_df.empty:
        return games_df

    games_df = games_df.copy()
    weather_rows = []

    for idx, row in games_df.iterrows():
        home = normalize_team(str(row.get("home_team", "")))
        coords = STADIUM_COORDS.get(home)

        game_date = row.get("game_date")
        if pd.isna(game_date):
            weather_rows.append(_default_weather())
            continue

        if not isinstance(game_date, datetime):
            game_date = pd.to_datetime(game_date).to_pydatetime()

        # Default to 7pm local if no time info
        game_dt = game_date.replace(hour=19, minute=0) if game_date.hour == 0 else game_date

        if coords:
            w = fetch_game_weather(coords[0], coords[1], game_dt)
        else:
            w = _default_weather()

        weather_rows.append(w)

    weather_df = pd.DataFrame(weather_rows)
    for col in weather_df.columns:
        games_df[col] = weather_df[col].values

    return games_df


if __name__ == "__main__":
    # Quick test
    from datetime import datetime
    w = fetch_game_weather(41.9484, -87.6553, datetime(2025, 7, 4, 19, 0))
    print("Wrigley weather sample:", w)
