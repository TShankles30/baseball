"""
Fetches umpire assignments from MLB Stats API and enriches with historical stats.
"""
import sys
import logging
from datetime import date
from pathlib import Path
from typing import Optional, List

import requests
import pandas as pd

sys.path.insert(0, '..')
from pipeline.data_freshness import update_freshness, record_error

logger = logging.getLogger(__name__)

STATSAPI_BASE = "https://statsapi.mlb.com/api/v1"
STATSAPI_TIMEOUT = 20
UMPIRES_CSV = Path(__file__).resolve().parents[1] / 'data' / 'reference' / 'umpires.csv'

_ump_stats_cache: Optional[pd.DataFrame] = None


def _get(url: str, params: Optional[dict] = None) -> dict:
    resp = requests.get(url, params=params, timeout=STATSAPI_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _load_umpire_stats() -> pd.DataFrame:
    global _ump_stats_cache
    if _ump_stats_cache is not None:
        return _ump_stats_cache
    if not UMPIRES_CSV.exists():
        logger.warning("umpires.csv not found at %s", UMPIRES_CSV)
        _ump_stats_cache = pd.DataFrame(columns=[
            'umpire_name', 'k_rate_boost', 'bb_rate_boost',
            'run_environment_factor', 'games_called', 'era',
        ])
        return _ump_stats_cache
    _ump_stats_cache = pd.read_csv(UMPIRES_CSV)
    return _ump_stats_cache


def _fetch_game_officials(game_pk: int) -> List[dict]:
    try:
        data = _get(f"{STATSAPI_BASE}/game/{game_pk}/feed/live")
        officials = data.get('liveData', {}).get('boxscore', {}).get('officials', [])
        return officials
    except Exception as e:
        logger.error("Failed to fetch officials for game_pk=%d: %s", game_pk, e)
        record_error('umpire_assignments', str(e))
        return []


def _extract_crew(officials: List[dict]) -> dict:
    result = {
        'home_plate_ump': None,
        'first_base_ump': None,
        'second_base_ump': None,
        'third_base_ump': None,
        'left_field_ump': None,
        'right_field_ump': None,
    }

    position_map = {
        'Home Plate': 'home_plate_ump',
        'First Base': 'first_base_ump',
        'Second Base': 'second_base_ump',
        'Third Base': 'third_base_ump',
        'Left Field': 'left_field_ump',
        'Right Field': 'right_field_ump',
    }

    for official in officials:
        official_type = official.get('officialType', '')
        key = position_map.get(official_type)
        if key:
            result[key] = official.get('official', {}).get('fullName')

    return result


def fetch_umpires_for_game(game_pk: int) -> dict:
    officials = _fetch_game_officials(game_pk)
    crew = _extract_crew(officials)
    crew['game_pk'] = game_pk

    hp_ump = crew.get('home_plate_ump')
    if hp_ump:
        ump_stats = _get_umpire_stats(hp_ump)
        crew.update({
            'hp_ump_k_rate_boost': ump_stats.get('k_rate_boost'),
            'hp_ump_bb_rate_boost': ump_stats.get('bb_rate_boost'),
            'hp_ump_run_factor': ump_stats.get('run_environment_factor'),
            'hp_ump_games_called': ump_stats.get('games_called'),
        })

    update_freshness('umpire_assignments')
    return crew


def _get_umpire_stats(umpire_name: str) -> dict:
    stats_df = _load_umpire_stats()
    row = stats_df[stats_df['umpire_name'] == umpire_name]
    if row.empty:
        return {}
    return row.iloc[0].to_dict()


def fetch_umpires_for_date(target_date: Optional[date] = None) -> pd.DataFrame:
    if target_date is None:
        target_date = date.today()

    date_str = target_date.strftime('%Y-%m-%d')
    try:
        data = _get(
            f"{STATSAPI_BASE}/schedule",
            params={'sportId': 1, 'date': date_str, 'gameType': 'R', 'hydrate': 'officials'}
        )
    except Exception as e:
        logger.error("Failed to fetch schedule with officials for %s: %s", date_str, e)
        record_error('umpire_assignments', str(e))
        return pd.DataFrame()

    rows = []
    for day in data.get('dates', []):
        for game in day.get('games', []):
            game_pk = game.get('gamePk')
            if game_pk is None:
                continue

            officials = game.get('officials', [])
            if not officials:
                crew = fetch_umpires_for_game(game_pk)
            else:
                crew = _extract_crew(officials)
                crew['game_pk'] = game_pk

                hp_ump = crew.get('home_plate_ump')
                if hp_ump:
                    ump_stats = _get_umpire_stats(hp_ump)
                    crew.update({
                        'hp_ump_k_rate_boost': ump_stats.get('k_rate_boost'),
                        'hp_ump_bb_rate_boost': ump_stats.get('bb_rate_boost'),
                        'hp_ump_run_factor': ump_stats.get('run_environment_factor'),
                        'hp_ump_games_called': ump_stats.get('games_called'),
                    })

            home = game.get('teams', {}).get('home', {}).get('team', {}).get('abbreviation', '')
            away = game.get('teams', {}).get('away', {}).get('team', {}).get('abbreviation', '')
            crew['home_team'] = home
            crew['away_team'] = away
            crew['game_date'] = date_str

            rows.append(crew)

    update_freshness('umpire_assignments')
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def get_umpire_stats_summary() -> pd.DataFrame:
    return _load_umpire_stats()
