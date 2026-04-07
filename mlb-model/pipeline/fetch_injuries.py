"""
Fetches MLB injury and transaction data from MLB Stats API.
Detects late scratches within 90 minutes of first pitch.
"""
import sys
import logging
from datetime import date, datetime, timedelta
from typing import Optional, List

import requests
import pandas as pd

sys.path.insert(0, '..')
from pipeline.data_freshness import update_freshness, record_error

logger = logging.getLogger(__name__)

STATSAPI_BASE = "https://statsapi.mlb.com/api/v1"
STATSAPI_TIMEOUT = 20
LATE_SCRATCH_WINDOW_MINUTES = 90
IL_ROSTER_TYPES = ['60Day', '10Day', '7Day', 'Restricted', 'Bereavement', 'Paternity', 'Suspended']


def _get(url: str, params: Optional[dict] = None) -> dict:
    resp = requests.get(url, params=params, timeout=STATSAPI_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _fetch_il_transactions(season: int, start_date: str, end_date: str) -> List[dict]:
    try:
        data = _get(
            f"{STATSAPI_BASE}/transactions",
            params={
                'sportId': 1,
                'startDate': start_date,
                'endDate': end_date,
            }
        )
        return data.get('transactions', [])
    except Exception as e:
        logger.error("Failed to fetch IL transactions: %s", e)
        record_error('injuries', str(e))
        return []


def _parse_transaction(txn: dict) -> Optional[dict]:
    txn_type = txn.get('typeCode', '')
    if txn_type not in ('DL', 'IL', 'OUTR', 'SCRT'):
        return None

    person = txn.get('person', {})
    team = txn.get('toTeam', txn.get('fromTeam', {}))

    return {
        'player_id': person.get('id'),
        'player_name': person.get('fullName', ''),
        'team': team.get('abbreviation', ''),
        'injury_type': txn.get('description', ''),
        'is_on_il': txn_type in ('DL', 'IL'),
        'transaction_type': txn_type,
        'transaction_date': txn.get('date', ''),
        'expected_return': txn.get('resolutionDate'),
        'scratched_today': False,
    }


def fetch_injuries(target_date: Optional[date] = None) -> pd.DataFrame:
    if target_date is None:
        target_date = date.today()

    date_str = target_date.strftime('%Y-%m-%d')
    start = (target_date - timedelta(days=30)).strftime('%Y-%m-%d')

    transactions = _fetch_il_transactions(target_date.year, start, date_str)

    rows = []
    for txn in transactions:
        parsed = _parse_transaction(txn)
        if parsed:
            rows.append(parsed)

    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=[
        'player_id', 'player_name', 'team', 'injury_type',
        'is_on_il', 'transaction_type', 'transaction_date',
        'expected_return', 'scratched_today',
    ])

    update_freshness('injuries')
    return df


def fetch_team_roster_with_il(team_id: int) -> pd.DataFrame:
    try:
        data = _get(
            f"{STATSAPI_BASE}/teams/{team_id}/roster",
            params={'rosterType': 'fullRoster', 'hydrate': 'person(stats(type=season))'}
        )
        roster = data.get('roster', [])
    except Exception as e:
        logger.error("Failed to fetch roster for team_id=%d: %s", team_id, e)
        record_error('injuries', str(e))
        return pd.DataFrame()

    rows = []
    for entry in roster:
        person = entry.get('person', {})
        status = entry.get('status', {})
        rows.append({
            'player_id': person.get('id'),
            'player_name': person.get('fullName', ''),
            'position': entry.get('position', {}).get('abbreviation', ''),
            'roster_status': status.get('description', ''),
            'is_on_il': status.get('code', '') in ('D10', 'D60', 'D7'),
        })

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def detect_late_scratches(
    lineups_df: pd.DataFrame,
    injuries_df: pd.DataFrame,
    games_df: pd.DataFrame,
) -> pd.DataFrame:
    now = datetime.utcnow()
    cutoff = now + timedelta(minutes=LATE_SCRATCH_WINDOW_MINUTES)

    upcoming = games_df[
        pd.to_datetime(games_df['game_datetime']) <= cutoff
    ].copy() if 'game_datetime' in games_df.columns else pd.DataFrame()

    if upcoming.empty or injuries_df.empty:
        return pd.DataFrame(columns=['player_id', 'player_name', 'team', 'game_id', 'scratch_type'])

    scratched_ids = set(
        injuries_df[injuries_df['scratched_today'] == True]['player_id'].dropna().tolist()
    )

    scratch_rows = []
    for _, game in upcoming.iterrows():
        game_id = game.get('game_id', '')
        for side in ('home_lineup', 'away_lineup'):
            lineup = lineups_df[lineups_df['game_pk'] == game.get('game_pk', -1)]
            if lineup.empty:
                continue
            players = lineup.iloc[0].get(side, [])
            for player in players:
                pid = player.get('player_id')
                if pid in scratched_ids:
                    scratch_rows.append({
                        'player_id': pid,
                        'player_name': player.get('name', ''),
                        'team': game['home_team'] if side == 'home_lineup' else game['away_team'],
                        'game_id': game_id,
                        'scratch_type': 'late_scratch',
                    })

    update_freshness('injuries')
    return pd.DataFrame(scratch_rows) if scratch_rows else pd.DataFrame(
        columns=['player_id', 'player_name', 'team', 'game_id', 'scratch_type']
    )


def get_active_il_players() -> pd.DataFrame:
    try:
        data = _get(
            f"{STATSAPI_BASE}/transactions",
            params={
                'sportId': 1,
                'startDate': (date.today() - timedelta(days=90)).strftime('%Y-%m-%d'),
                'endDate': date.today().strftime('%Y-%m-%d'),
            }
        )
        transactions = data.get('transactions', [])
    except Exception as e:
        logger.error("Failed to fetch active IL: %s", e)
        return pd.DataFrame()

    rows = []
    for txn in transactions:
        if txn.get('typeCode') in ('DL', 'IL'):
            parsed = _parse_transaction(txn)
            if parsed:
                rows.append(parsed)

    update_freshness('injuries')
    return pd.DataFrame(rows) if rows else pd.DataFrame()
