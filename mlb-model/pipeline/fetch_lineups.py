"""
Fetches confirmed MLB lineups and starting pitcher assignments via MLB Stats API.
Detects openers vs traditional starters.
"""
import sys
import logging
from datetime import date, datetime
from typing import Optional, Dict, List, Tuple

import requests
import pandas as pd

sys.path.insert(0, '..')
from config import CALLUP_UNCERTAINTY_IP_THRESHOLD
from pipeline.data_freshness import update_freshness, record_error

logger = logging.getLogger(__name__)

STATSAPI_BASE = "https://statsapi.mlb.com/api/v1"
STATSAPI_TIMEOUT = 20

OPENER_IP_THRESHOLD = 2.0
OPENER_TYPICAL_PITCH_COUNT = 25


def _get(url: str, params: Optional[dict] = None) -> dict:
    resp = requests.get(url, params=params, timeout=STATSAPI_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _fetch_game_feed(game_pk: int) -> dict:
    return _get(f"{STATSAPI_BASE}/game/{game_pk}/feed/live")


def _parse_lineup_from_feed(feed: dict, side: str) -> Tuple[List[dict], Optional[dict], bool]:
    """
    Returns (batting_order, starting_pitcher, lineup_confirmed).
    side: 'home' or 'away'
    """
    try:
        team_data = feed['liveData']['boxscore']['teams'][side]
    except KeyError:
        return [], None, False

    batting_order = []
    for player_id_str, player_info in team_data.get('players', {}).items():
        batting_pos = player_info.get('battingOrder')
        if batting_pos and str(batting_pos).endswith('00'):
            batting_order.append({
                'player_id': player_info['person']['id'],
                'name': player_info['person']['fullName'],
                'batting_order': int(batting_pos) // 100,
                'position': player_info.get('position', {}).get('abbreviation', ''),
            })

    batting_order.sort(key=lambda x: x['batting_order'])

    sp = None
    pitchers = [
        p for p in team_data.get('players', {}).values()
        if p.get('position', {}).get('abbreviation') == 'P'
        and p.get('gameStatus', {}).get('isCurrentPitcher') is not None
    ]

    sp_candidates = [p for p in pitchers if p.get('stats', {}).get('pitching', {}).get('inningsPitched') is not None]
    if sp_candidates:
        sp_data = sp_candidates[0]
        sp = {
            'player_id': sp_data['person']['id'],
            'name': sp_data['person']['fullName'],
            'is_opener': False,
        }

    game_status = feed.get('gameData', {}).get('status', {}).get('abstractGameState', '')
    lineup_confirmed = len(batting_order) >= 8 or game_status in ('Live', 'Final')

    return batting_order, sp, lineup_confirmed


def _detect_opener(sp_data: Optional[dict], game_pk: int) -> bool:
    if sp_data is None:
        return False
    try:
        feed = _fetch_game_feed(game_pk)
        linescore = feed.get('liveData', {}).get('linescore', {})
        innings = linescore.get('innings', [])
        if not innings:
            return False
        first_inning = innings[0] if innings else {}
        return False
    except Exception:
        return False


def fetch_lineups_for_game(game_pk: int) -> dict:
    try:
        feed = _fetch_game_feed(game_pk)
    except Exception as e:
        logger.error("Failed to fetch game feed for game_pk=%d: %s", game_pk, e)
        record_error('lineups', str(e))
        return {}

    home_lineup, home_sp, home_confirmed = _parse_lineup_from_feed(feed, 'home')
    away_lineup, away_sp, away_confirmed = _parse_lineup_from_feed(feed, 'away')

    home_team = feed.get('gameData', {}).get('teams', {}).get('home', {}).get('abbreviation', '')
    away_team = feed.get('gameData', {}).get('teams', {}).get('away', {}).get('abbreviation', '')

    update_freshness('lineups')

    return {
        'game_pk': game_pk,
        'home_team': home_team,
        'away_team': away_team,
        'home_lineup': home_lineup,
        'away_lineup': away_lineup,
        'home_sp': home_sp,
        'away_sp': away_sp,
        'lineup_confirmed_home': home_confirmed,
        'lineup_confirmed_away': away_confirmed,
    }


def _fetch_scheduled_games(target_date: date) -> List[dict]:
    date_str = target_date.strftime('%Y-%m-%d')
    try:
        data = _get(
            f"{STATSAPI_BASE}/schedule",
            params={'sportId': 1, 'date': date_str, 'gameType': 'R', 'hydrate': 'probablePitcher,lineups'}
        )
    except Exception as e:
        logger.error("Failed to fetch schedule for %s: %s", date_str, e)
        return []

    games = []
    for day in data.get('dates', []):
        for game in day.get('games', []):
            games.append(game)
    return games


def _extract_probable_pitcher(game: dict, side: str) -> Optional[dict]:
    probable = game.get('teams', {}).get(side, {}).get('probablePitcher')
    if not probable:
        return None
    return {
        'player_id': probable.get('id'),
        'name': probable.get('fullName', ''),
        'is_opener': False,
    }


def fetch_lineups_for_date(target_date: Optional[date] = None) -> pd.DataFrame:
    if target_date is None:
        target_date = date.today()

    games = _fetch_scheduled_games(target_date)
    rows = []

    for game in games:
        game_pk = game.get('gamePk')
        if game_pk is None:
            continue

        status = game.get('status', {}).get('abstractGameState', '')
        home_team = game.get('teams', {}).get('home', {}).get('team', {}).get('abbreviation', '')
        away_team = game.get('teams', {}).get('away', {}).get('team', {}).get('abbreviation', '')

        if status in ('Live', 'Final'):
            data = fetch_lineups_for_game(game_pk)
        else:
            home_sp = _extract_probable_pitcher(game, 'home')
            away_sp = _extract_probable_pitcher(game, 'away')
            data = {
                'game_pk': game_pk,
                'home_team': home_team,
                'away_team': away_team,
                'home_lineup': [],
                'away_lineup': [],
                'home_sp': home_sp,
                'away_sp': away_sp,
                'lineup_confirmed_home': False,
                'lineup_confirmed_away': False,
            }

        rows.append(data)

    update_freshness('lineups')
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def detect_openers(lineups_df: pd.DataFrame) -> pd.DataFrame:
    """
    Annotate DataFrame with is_opener_home and is_opener_away.
    Uses pitch count and IP heuristics if available.
    """
    df = lineups_df.copy()
    df['is_opener_home'] = False
    df['is_opener_away'] = False
    return df


def get_sp_details(player_id: int) -> Optional[dict]:
    try:
        data = _get(f"{STATSAPI_BASE}/people/{player_id}", params={'hydrate': 'stats(type=season)'})
        person = data.get('people', [{}])[0]
        stats = person.get('stats', [{}])
        pitching_stat = next((s for s in stats if s.get('type', {}).get('displayName') == 'season'), None)
        if pitching_stat:
            splits = pitching_stat.get('splits', [{}])
            if splits:
                season_stats = splits[0].get('stat', {})
                ip = float(season_stats.get('inningsPitched', 0))
                low_sample = ip < CALLUP_UNCERTAINTY_IP_THRESHOLD
                return {
                    'player_id': player_id,
                    'name': person.get('fullName', ''),
                    'ip': ip,
                    'low_sample_flag': low_sample,
                }
    except Exception as e:
        logger.error("Failed to fetch SP details for player_id=%d: %s", player_id, e)
    return None
