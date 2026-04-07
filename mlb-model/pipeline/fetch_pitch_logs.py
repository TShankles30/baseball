"""
Fetches pitcher recent pitch logs (last 2 starts) for fatigue and bullpen availability modeling.
"""
import sys
import logging
from datetime import date, datetime, timedelta
from typing import Optional, List, Dict

import requests
import pandas as pd

sys.path.insert(0, '..')

logger = logging.getLogger(__name__)

STATSAPI_BASE = "https://statsapi.mlb.com/api/v1"
STATSAPI_TIMEOUT = 20

HIGH_STRESS_PITCH_THRESHOLD = 90
VERY_HIGH_STRESS_PITCH_THRESHOLD = 110
IDEAL_REST_DAYS = 5
BULLPEN_HIGH_LEVERAGE_THRESHOLD = 30


def _get(url: str, params: Optional[dict] = None) -> dict:
    resp = requests.get(url, params=params, timeout=STATSAPI_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _compute_stress_index(pitches: int, days_rest: int) -> float:
    pitch_factor = min(pitches / HIGH_STRESS_PITCH_THRESHOLD, 1.5)
    rest_factor = max(0.5, 1.0 - (days_rest - IDEAL_REST_DAYS) * 0.05)
    return round(pitch_factor * rest_factor, 3)


def _fetch_pitcher_game_log(player_id: int, season: int) -> List[dict]:
    try:
        data = _get(
            f"{STATSAPI_BASE}/people/{player_id}/stats",
            params={
                'stats': 'gameLog',
                'group': 'pitching',
                'season': season,
                'hydrate': 'team',
            }
        )
        splits = data.get('stats', [{}])[0].get('splits', [])
        return splits
    except Exception as e:
        logger.error("Failed to fetch game log for pitcher %d: %s", player_id, e)
        return []


def fetch_pitch_log(player_id: int, target_date: Optional[date] = None, num_starts: int = 2) -> dict:
    if target_date is None:
        target_date = date.today()

    season = target_date.year
    splits = _fetch_pitcher_game_log(player_id, season)

    past_starts = []
    for split in splits:
        game_date_str = split.get('date', '')
        try:
            game_date = datetime.strptime(game_date_str, '%Y-%m-%d').date()
        except ValueError:
            continue

        if game_date >= target_date:
            continue

        stat = split.get('stat', {})
        ip_str = str(stat.get('inningsPitched', '0.0'))
        try:
            ip = float(ip_str)
        except ValueError:
            ip = 0.0

        pitches = stat.get('numberOfPitches', 0) or 0
        past_starts.append({
            'date': game_date,
            'ip': ip,
            'pitches': pitches,
            'hits': stat.get('hits', 0),
            'walks': stat.get('baseOnBalls', 0),
            'strikeouts': stat.get('strikeOuts', 0),
            'earned_runs': stat.get('earnedRuns', 0),
        })

    past_starts.sort(key=lambda x: x['date'], reverse=True)
    recent = past_starts[:num_starts]

    if not recent:
        return {
            'pitcher_id': player_id,
            'last_start_pitches': None,
            'last_start_date': None,
            'second_last_start_pitches': None,
            'second_last_start_date': None,
            'days_rest': None,
            'stress_index': None,
            'total_pitches_last_2': None,
            'high_stress_flag': False,
        }

    last = recent[0]
    days_rest = (target_date - last['date']).days
    stress_index = _compute_stress_index(last['pitches'], days_rest)

    result = {
        'pitcher_id': player_id,
        'last_start_pitches': last['pitches'],
        'last_start_date': last['date'].isoformat(),
        'last_start_ip': last['ip'],
        'days_rest': days_rest,
        'stress_index': stress_index,
        'high_stress_flag': last['pitches'] >= HIGH_STRESS_PITCH_THRESHOLD,
        'very_high_stress_flag': last['pitches'] >= VERY_HIGH_STRESS_PITCH_THRESHOLD,
    }

    if len(recent) >= 2:
        second = recent[1]
        result['second_last_start_pitches'] = second['pitches']
        result['second_last_start_date'] = second['date'].isoformat()
        result['total_pitches_last_2'] = last['pitches'] + second['pitches']
    else:
        result['second_last_start_pitches'] = None
        result['second_last_start_date'] = None
        result['total_pitches_last_2'] = last['pitches']

    return result


def fetch_bullpen_usage(team_id: int, target_date: Optional[date] = None, days_back: int = 3) -> pd.DataFrame:
    if target_date is None:
        target_date = date.today()

    start = (target_date - timedelta(days=days_back)).strftime('%Y-%m-%d')
    end = (target_date - timedelta(days=1)).strftime('%Y-%m-%d')

    try:
        data = _get(
            f"{STATSAPI_BASE}/schedule",
            params={
                'sportId': 1,
                'startDate': start,
                'endDate': end,
                'teamId': team_id,
                'gameType': 'R',
                'hydrate': 'boxscore',
            }
        )
    except Exception as e:
        logger.error("Failed to fetch team schedule for bullpen usage (team=%d): %s", team_id, e)
        return pd.DataFrame()

    reliever_rows = []
    for day in data.get('dates', []):
        for game in day.get('games', []):
            game_pk = game.get('gamePk')
            game_date = day.get('date')
            boxscore = game.get('boxscore', {})

            for side in ('home', 'away'):
                team_data = boxscore.get('teams', {}).get(side, {})
                if team_data.get('team', {}).get('id') != team_id:
                    continue

                pitchers = [
                    p for p in team_data.get('players', {}).values()
                    if p.get('position', {}).get('abbreviation') == 'P'
                ]

                for pitcher in pitchers:
                    stats = pitcher.get('stats', {}).get('pitching', {})
                    ip_str = str(stats.get('inningsPitched', '0.0'))
                    try:
                        ip = float(ip_str)
                    except ValueError:
                        ip = 0.0

                    pitches = stats.get('numberOfPitches', 0) or 0

                    if pitches > 0:
                        reliever_rows.append({
                            'player_id': pitcher.get('person', {}).get('id'),
                            'name': pitcher.get('person', {}).get('fullName', ''),
                            'game_pk': game_pk,
                            'game_date': game_date,
                            'ip': ip,
                            'pitches': pitches,
                            'is_high_leverage': pitches >= BULLPEN_HIGH_LEVERAGE_THRESHOLD,
                        })

    return pd.DataFrame(reliever_rows) if reliever_rows else pd.DataFrame()


def fetch_pitch_logs_for_games(games_df: pd.DataFrame, target_date: Optional[date] = None) -> pd.DataFrame:
    if target_date is None:
        target_date = date.today()

    rows = []
    for _, game in games_df.iterrows():
        for sp_col in ('home_sp', 'away_sp'):
            sp = game.get(sp_col)
            if sp and isinstance(sp, dict):
                player_id = sp.get('player_id')
                if player_id:
                    log = fetch_pitch_log(player_id, target_date)
                    log['side'] = 'home' if sp_col == 'home_sp' else 'away'
                    log['game_pk'] = game.get('game_pk')
                    rows.append(log)

    return pd.DataFrame(rows) if rows else pd.DataFrame()
