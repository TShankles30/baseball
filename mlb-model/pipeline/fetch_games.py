"""
Fetches MLB schedule and game data, filtering out spring training.
"""
import sys
import logging
from datetime import datetime, date
from typing import Optional

import pandas as pd
import pybaseball

sys.path.insert(0, '..')
from config import OPENING_DAY, DH_INNINGS

logger = logging.getLogger(__name__)

TEAM_ABBREV_MAP = {
    'ARI': 'ARI', 'ATL': 'ATL', 'BAL': 'BAL', 'BOS': 'BOS',
    'CHC': 'CHC', 'CWS': 'CWS', 'CIN': 'CIN', 'CLE': 'CLE',
    'COL': 'COL', 'DET': 'DET', 'HOU': 'HOU', 'KC':  'KC',
    'LAA': 'LAA', 'LAD': 'LAD', 'MIA': 'MIA', 'MIL': 'MIL',
    'MIN': 'MIN', 'NYM': 'NYM', 'NYY': 'NYY', 'OAK': 'OAK',
    'PHI': 'PHI', 'PIT': 'PIT', 'SD':  'SD',  'SF':  'SF',
    'SEA': 'SEA', 'STL': 'STL', 'TB':  'TB',  'TEX': 'TEX',
    'TOR': 'TOR', 'WSH': 'WSH',
}


def _opening_day_for_season(season: int) -> date:
    if season in OPENING_DAY:
        return datetime.strptime(OPENING_DAY[season], '%Y-%m-%d').date()
    # Fallback: late March of that year
    return date(season, 3, 28)


def _build_game_id(row: pd.Series) -> str:
    dt = row['game_date']
    home = row['home_team']
    game_num = row.get('game_number', 1)
    return f"{dt.strftime('%Y%m%d')}_{home}_{int(game_num)}"


def _detect_doubleheaders(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    counts = df.groupby(['game_date', 'home_team'])['game_date'].transform('count')
    df['is_doubleheader'] = counts > 1
    df['game_number'] = df.groupby(['game_date', 'home_team']).cumcount() + 1
    return df


def fetch_schedule(season: int, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    opening = _opening_day_for_season(season)

    if start_date is None:
        start_date = opening.strftime('%Y-%m-%d')
    else:
        given = datetime.strptime(start_date, '%Y-%m-%d').date()
        if given < opening:
            logger.warning(
                "Requested start_date %s is before Opening Day %s for season %d; clamping.",
                start_date, opening, season
            )
            start_date = opening.strftime('%Y-%m-%d')

    if end_date is None:
        end_date = f"{season}-11-30"

    logger.info("Fetching schedule season=%d from %s to %s", season, start_date, end_date)

    try:
        schedule = pybaseball.schedule_and_record(season, 'NYY')
    except Exception:
        pass

    raw = _fetch_via_statsapi(season, start_date, end_date)
    return raw


def _fetch_via_statsapi(season: int, start_date: str, end_date: str) -> pd.DataFrame:
    import requests

    opening = _opening_day_for_season(season)
    url = (
        "https://statsapi.mlb.com/api/v1/schedule"
        f"?sportId=1&season={season}"
        f"&startDate={start_date}&endDate={end_date}"
        "&gameType=R&hydrate=venue,teams"
    )

    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    rows = []
    for day in data.get('dates', []):
        game_date = datetime.strptime(day['date'], '%Y-%m-%d').date()
        if game_date < opening:
            continue
        for game in day.get('games', []):
            status = game.get('status', {}).get('abstractGameState', '')
            if status == 'Preview' or game.get('gameType') != 'R':
                continue

            game_pk = game['gamePk']
            game_datetime_str = game.get('gameDate', '')
            try:
                game_datetime = datetime.strptime(game_datetime_str, '%Y-%m-%dT%H:%M:%SZ')
            except (ValueError, TypeError):
                game_datetime = None

            home = game['teams']['home']['team'].get('abbreviation', '')
            away = game['teams']['away']['team'].get('abbreviation', '')
            venue = game.get('venue', {}).get('name', '')
            description = game.get('description', '')
            is_seven_inning = 'seven' in description.lower() or game.get('scheduledInnings', 9) == DH_INNINGS

            rows.append({
                'game_pk': game_pk,
                'game_date': game_date,
                'game_datetime': game_datetime,
                'home_team': home,
                'away_team': away,
                'venue': venue,
                'is_seven_inning_game': is_seven_inning,
                'season': season,
            })

    if not rows:
        return pd.DataFrame(columns=[
            'game_id', 'game_date', 'game_datetime', 'home_team', 'away_team',
            'venue', 'is_doubleheader', 'game_number', 'is_seven_inning_game', 'season'
        ])

    df = pd.DataFrame(rows)
    df = _detect_doubleheaders(df)
    df['game_id'] = df.apply(_build_game_id, axis=1)

    return df[[
        'game_id', 'game_date', 'game_datetime', 'home_team', 'away_team',
        'venue', 'is_doubleheader', 'game_number', 'is_seven_inning_game', 'season'
    ]].copy()


def fetch_todays_games(target_date: Optional[date] = None) -> pd.DataFrame:
    if target_date is None:
        target_date = date.today()
    season = target_date.year
    date_str = target_date.strftime('%Y-%m-%d')
    return _fetch_via_statsapi(season, date_str, date_str)


def fetch_games_for_date_range(start: str, end: str) -> pd.DataFrame:
    start_dt = datetime.strptime(start, '%Y-%m-%d').date()
    end_dt = datetime.strptime(end, '%Y-%m-%d').date()
    seasons = list(range(start_dt.year, end_dt.year + 1))

    frames = []
    for season in seasons:
        s = max(start, f"{season}-01-01")
        e = min(end, f"{season}-12-31")
        frames.append(_fetch_via_statsapi(season, s, e))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
