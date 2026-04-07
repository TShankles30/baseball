"""
Fetches and tracks trade activity from MLB Stats API transactions endpoint
and a local trade_log.csv reference file.
"""
import sys
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

sys.path.insert(0, '..')
from config import TRADE_DEADLINE_IMPACT_DAYS, TRADE_SIGNIFICANT_WRC_FLOOR
from pipeline.data_freshness import update_freshness, record_error

logger = logging.getLogger(__name__)

STATSAPI_BASE = "https://statsapi.mlb.com/api/v1"
STATSAPI_TIMEOUT = 20
TRADE_LOG_CSV = Path(__file__).resolve().parents[1] / 'data' / 'reference' / 'trade_log.csv'

TRADE_TYPE_CODES = {'TR', 'TRADE', 'OUTR'}


def _get(url: str, params: Optional[dict] = None) -> dict:
    resp = requests.get(url, params=params, timeout=STATSAPI_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _load_trade_log_csv() -> pd.DataFrame:
    if not TRADE_LOG_CSV.exists():
        logger.info("trade_log.csv not found at %s; skipping CSV source.", TRADE_LOG_CSV)
        return pd.DataFrame(columns=[
            'player_id', 'player_name', 'from_team', 'to_team', 'trade_date', 'player_wrc'
        ])
    df = pd.read_csv(TRADE_LOG_CSV, parse_dates=['trade_date'])
    logger.info("Loaded %d rows from trade_log.csv", len(df))
    return df


def _fetch_api_transactions(start_date: str, end_date: str) -> pd.DataFrame:
    try:
        data = _get(
            f"{STATSAPI_BASE}/transactions",
            params={'sportId': 1, 'startDate': start_date, 'endDate': end_date}
        )
    except Exception as e:
        logger.error("Failed to fetch MLB transactions from API: %s", e)
        record_error('trades', str(e))
        return pd.DataFrame()

    rows = []
    for txn in data.get('transactions', []):
        type_code = txn.get('typeCode', '')
        description = txn.get('description', '').lower()
        is_trade = type_code in TRADE_TYPE_CODES or 'traded' in description

        if not is_trade:
            continue

        person = txn.get('person', {})
        from_team = txn.get('fromTeam', {}).get('abbreviation', '')
        to_team = txn.get('toTeam', {}).get('abbreviation', '')
        trade_date_str = txn.get('date', '')

        try:
            trade_date = datetime.strptime(trade_date_str, '%Y-%m-%d').date()
        except ValueError:
            trade_date = None

        rows.append({
            'player_id': person.get('id'),
            'player_name': person.get('fullName', ''),
            'from_team': from_team,
            'to_team': to_team,
            'trade_date': trade_date,
            'player_wrc': None,
            'source': 'mlb_api',
        })

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fetch_trades(
    target_date: Optional[date] = None,
    lookback_days: int = 60,
) -> pd.DataFrame:
    if target_date is None:
        target_date = date.today()

    start = (target_date - timedelta(days=lookback_days)).strftime('%Y-%m-%d')
    end = target_date.strftime('%Y-%m-%d')

    csv_df = _load_trade_log_csv()
    api_df = _fetch_api_transactions(start, end)

    frames = []
    if not csv_df.empty:
        csv_df['source'] = 'csv'
        frames.append(csv_df)
    if not api_df.empty:
        frames.append(api_df)

    if not frames:
        update_freshness('trades')
        return pd.DataFrame(columns=[
            'player_id', 'player_name', 'from_team', 'to_team', 'trade_date', 'player_wrc'
        ])

    combined = pd.concat(frames, ignore_index=True)

    if 'trade_date' in combined.columns:
        combined['trade_date'] = pd.to_datetime(combined['trade_date'], errors='coerce')

    if 'player_id' in combined.columns:
        combined = combined.drop_duplicates(subset=['player_id', 'trade_date'], keep='first')

    update_freshness('trades')
    return combined


def get_significant_recent_trades(target_date: Optional[date] = None) -> pd.DataFrame:
    if target_date is None:
        target_date = date.today()

    trades = fetch_trades(target_date, lookback_days=TRADE_DEADLINE_IMPACT_DAYS)

    if trades.empty:
        return trades

    if 'player_wrc' in trades.columns:
        significant = trades[trades['player_wrc'].fillna(0) >= TRADE_SIGNIFICANT_WRC_FLOOR]
    else:
        significant = trades

    if 'trade_date' in trades.columns:
        cutoff = pd.Timestamp(target_date) - pd.Timedelta(days=TRADE_DEADLINE_IMPACT_DAYS)
        significant = significant[pd.to_datetime(significant['trade_date'], errors='coerce') >= cutoff]

    return significant


def flag_teams_with_recent_trades(
    games_df: pd.DataFrame,
    target_date: Optional[date] = None,
) -> pd.DataFrame:
    df = games_df.copy()
    trades = get_significant_recent_trades(target_date)

    if trades.empty:
        df['home_recent_trade_flag'] = False
        df['away_recent_trade_flag'] = False
        return df

    affected_teams = set(trades['to_team'].dropna().tolist()) | set(trades['from_team'].dropna().tolist())

    df['home_recent_trade_flag'] = df['home_team'].isin(affected_teams)
    df['away_recent_trade_flag'] = df['away_team'].isin(affected_teams)

    return df
