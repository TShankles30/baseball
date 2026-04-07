"""
Fetches real-time weather from NWS (weather.gov) API for each stadium.
Falls back to forecast data when NWS is unavailable.
"""
import sys
import logging
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any

import pandas as pd
import requests

sys.path.insert(0, '..')
from config import NWS_REFRESH_HOURS_BEFORE_GAME, RAIN_DELAY_PRECIP_THRESHOLD
from pipeline.data_freshness import update_freshness, record_error

logger = logging.getLogger(__name__)

NWS_POINTS_URL = "https://api.weather.gov/points/{lat},{lon}"
NWS_FORECAST_URL_HOURLY = "https://api.weather.gov/gridpoints/{office}/{gridX},{gridY}/forecast/hourly"
NWS_HEADERS = {"User-Agent": "MLBBettingModel/1.0 (contact@example.com)", "Accept": "application/geo+json"}
NWS_TIMEOUT = 15

STADIUMS_CSV = Path(__file__).resolve().parents[1] / 'data' / 'reference' / 'stadiums.csv'

OUTFIELD_DIRECTIONS = {
    'LF': (225, 270),
    'CF': (160, 225),
    'RF': (90, 160),
}

_stadium_cache: Optional[pd.DataFrame] = None
_nws_grid_cache: Dict[str, dict] = {}


def _load_stadiums() -> pd.DataFrame:
    global _stadium_cache
    if _stadium_cache is not None:
        return _stadium_cache
    if not STADIUMS_CSV.exists():
        logger.warning("stadiums.csv not found at %s", STADIUMS_CSV)
        return pd.DataFrame(columns=['team', 'venue', 'lat', 'lon', 'orientation_deg'])
    _stadium_cache = pd.read_csv(STADIUMS_CSV)
    return _stadium_cache


def _get_nws_grid(lat: float, lon: float) -> Optional[dict]:
    cache_key = f"{lat:.4f},{lon:.4f}"
    if cache_key in _nws_grid_cache:
        return _nws_grid_cache[cache_key]

    url = NWS_POINTS_URL.format(lat=round(lat, 4), lon=round(lon, 4))
    try:
        resp = requests.get(url, headers=NWS_HEADERS, timeout=NWS_TIMEOUT)
        resp.raise_for_status()
        props = resp.json()['properties']
        result = {
            'forecast_hourly': props['forecastHourly'],
            'office': props['gridId'],
            'gridX': props['gridX'],
            'gridY': props['gridY'],
        }
        _nws_grid_cache[cache_key] = result
        return result
    except Exception as e:
        logger.error("NWS grid lookup failed for (%s, %s): %s", lat, lon, e)
        return None


def _degrees_to_cardinal(deg: float) -> str:
    dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
    idx = round(deg / 45) % 8
    return dirs[idx]


def _wind_blowing_out(wind_dir_deg: float, stadium_orientation_deg: float) -> bool:
    """
    Returns True if wind is blowing toward the outfield.
    stadium_orientation_deg: compass heading from home plate toward CF.
    Wind 'blowing out' means wind direction is within 90 deg of that heading.
    """
    diff = abs((wind_dir_deg - stadium_orientation_deg + 180) % 360 - 180)
    return diff < 90


def _parse_nws_hourly(forecast_url: str, target_dt: datetime) -> Optional[dict]:
    try:
        resp = requests.get(forecast_url, headers=NWS_HEADERS, timeout=NWS_TIMEOUT)
        resp.raise_for_status()
        periods = resp.json()['properties']['periods']
    except Exception as e:
        logger.error("NWS hourly forecast fetch failed: %s", e)
        return None

    best = None
    best_diff = timedelta(hours=999)

    for period in periods:
        start_str = period.get('startTime', '')
        try:
            period_dt = datetime.fromisoformat(start_str)
            period_dt = period_dt.replace(tzinfo=None)
        except ValueError:
            continue
        diff = abs(period_dt - target_dt)
        if diff < best_diff:
            best_diff = diff
            best = period

    if best is None:
        return None

    wind_speed_str = best.get('windSpeed', '0 mph')
    try:
        wind_speed = float(wind_speed_str.split()[0])
    except (ValueError, IndexError):
        wind_speed = 0.0

    wind_dir_str = best.get('windDirection', 'N')
    wind_dir_map = {'N': 0, 'NE': 45, 'E': 90, 'SE': 135, 'S': 180, 'SW': 225, 'W': 270, 'NW': 315}
    wind_dir_deg = wind_dir_map.get(wind_dir_str, 0)

    precip_chance = best.get('probabilityOfPrecipitation', {}).get('value') or 0

    temp = best.get('temperature', 70)
    if best.get('temperatureUnit') == 'C':
        temp = temp * 9 / 5 + 32

    return {
        'temperature_f': float(temp),
        'wind_speed_mph': wind_speed,
        'wind_direction_deg': wind_dir_deg,
        'wind_direction_cardinal': wind_dir_str,
        'precipitation_prob': float(precip_chance) / 100.0,
        'short_forecast': best.get('shortForecast', ''),
    }


def fetch_weather_for_game(
    team: str,
    game_datetime: datetime,
    venue: Optional[str] = None,
) -> Optional[dict]:
    stadiums = _load_stadiums()
    row = stadiums[stadiums['team'] == team]
    if row.empty and venue:
        row = stadiums[stadiums['venue'] == venue]
    if row.empty:
        logger.warning("No stadium data found for team=%s venue=%s", team, venue)
        return None

    stadium = row.iloc[0]
    lat, lon = float(stadium['lat']), float(stadium['lon'])
    orientation_deg = float(stadium.get('orientation_deg', 180))

    now = datetime.utcnow()
    hours_until_game = (game_datetime - now).total_seconds() / 3600

    if hours_until_game > NWS_REFRESH_HOURS_BEFORE_GAME:
        logger.debug(
            "Game at %s is %.1f hours away; skipping NWS fetch (threshold=%d h)",
            game_datetime, hours_until_game, NWS_REFRESH_HOURS_BEFORE_GAME
        )
        return None

    grid = _get_nws_grid(lat, lon)
    if grid is None:
        return _fallback_forecast(lat, lon, game_datetime, orientation_deg, team)

    weather = _parse_nws_hourly(grid['forecast_hourly'], game_datetime)
    if weather is None:
        return _fallback_forecast(lat, lon, game_datetime, orientation_deg, team)

    weather['wind_out'] = _wind_blowing_out(weather['wind_direction_deg'], orientation_deg)
    weather['rain_likely'] = weather['precipitation_prob'] >= RAIN_DELAY_PRECIP_THRESHOLD
    weather['team'] = team
    weather['venue'] = stadium.get('venue', '')
    weather['source'] = 'nws'

    update_freshness('weather_nws')
    return weather


def _fallback_forecast(lat: float, lon: float, game_datetime: datetime, orientation_deg: float, team: str) -> Optional[dict]:
    logger.info("Using forecast fallback for lat=%s lon=%s", lat, lon)
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&hourly=temperature_2m,precipitation_probability,windspeed_10m,winddirection_10m"
            f"&temperature_unit=fahrenheit&windspeed_unit=mph&timezone=UTC"
        )
        resp = requests.get(url, timeout=NWS_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        hourly = data.get('hourly', {})
        times = hourly.get('time', [])
        if not times:
            return None

        target_str = game_datetime.strftime('%Y-%m-%dT%H:00')
        idx = None
        for i, t in enumerate(times):
            if t == target_str:
                idx = i
                break

        if idx is None:
            closest = min(range(len(times)), key=lambda i: abs(
                datetime.fromisoformat(times[i]) - game_datetime
            ))
            idx = closest

        temp = hourly.get('temperature_2m', [70])[idx]
        precip = (hourly.get('precipitation_probability', [0])[idx] or 0) / 100.0
        wind_speed = hourly.get('windspeed_10m', [0])[idx] or 0
        wind_dir = hourly.get('winddirection_10m', [0])[idx] or 0

        result = {
            'temperature_f': float(temp),
            'wind_speed_mph': float(wind_speed),
            'wind_direction_deg': float(wind_dir),
            'wind_direction_cardinal': _degrees_to_cardinal(wind_dir),
            'precipitation_prob': float(precip),
            'short_forecast': '',
            'wind_out': _wind_blowing_out(wind_dir, orientation_deg),
            'rain_likely': precip >= RAIN_DELAY_PRECIP_THRESHOLD,
            'team': team,
            'source': 'open_meteo_fallback',
        }
        update_freshness('weather_forecast')
        return result

    except Exception as e:
        logger.error("Fallback weather fetch failed: %s", e)
        record_error('weather_forecast', str(e))
        return None


def fetch_weather_all_games(games_df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for _, row in games_df.iterrows():
        gdt = row.get('game_datetime')
        if gdt is None:
            continue
        if not isinstance(gdt, datetime):
            try:
                gdt = pd.Timestamp(gdt).to_pydatetime()
            except Exception:
                continue

        home_weather = fetch_weather_for_game(
            team=row['home_team'],
            game_datetime=gdt,
            venue=row.get('venue'),
        )
        if home_weather:
            home_weather['game_id'] = row.get('game_id', '')
            results.append(home_weather)

    return pd.DataFrame(results) if results else pd.DataFrame()
