"""
Odds fetching from TheOddsAPI.
Snapshots every 60 minutes. Detects new line openings.
"""
from __future__ import annotations
import csv
import datetime
import logging
import os
import sys

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BOOKS
from pipeline.data_freshness import update_freshness

logger = logging.getLogger(__name__)

SNAPSHOTS_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'data', 'odds', 'snapshots')
LINE_OPEN_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'data', 'odds', 'line_open_log')
ODDS_API_URL   = 'https://api.the-odds-api.com/v4/sports/baseball_mlb/odds/'

EMPTY_COLUMNS = ['game_id', 'home_team', 'away_team', 'commence_time',
                  'book', 'bet_type', 'price', 'point', 'implied_prob', 'snapshot_time']


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------

def american_to_decimal(odds: int) -> float:
    odds = int(odds)
    if odds > 0:
        return round(odds / 100 + 1, 4)
    return round(100 / abs(odds) + 1, 4)


def implied_prob(american_odds: int) -> float:
    dec = american_to_decimal(american_odds)
    return round(1 / dec, 4)


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

def _parse_api_response(data: list, snapshot_ts: str) -> pd.DataFrame:
    rows = []
    for game in data:
        game_id = game.get('id', '')
        home_team = game.get('home_team', '')
        away_team = game.get('away_team', '')
        commence = game.get('commence_time', '')
        for bookmaker in game.get('bookmakers', []):
            book = bookmaker.get('key', '')
            if book not in BOOKS:
                continue
            for market in bookmaker.get('markets', []):
                mkt_key = market.get('key', '')
                bet_type_map = {
                    'h2h':     ['ml_home', 'ml_away'],
                    'spreads': ['rl_home', 'rl_away'],
                    'totals':  ['over', 'under'],
                }
                if mkt_key not in bet_type_map:
                    continue
                outcomes = market.get('outcomes', [])
                for i, outcome in enumerate(outcomes):
                    price = outcome.get('price', 0)
                    point = outcome.get('point', None)
                    try:
                        bet_types = bet_type_map[mkt_key]
                        bet_type = bet_types[i] if i < len(bet_types) else f"{mkt_key}_{i}"
                    except Exception:
                        bet_type = f"{mkt_key}_{i}"
                    rows.append({
                        'game_id': game_id,
                        'home_team': home_team,
                        'away_team': away_team,
                        'commence_time': commence,
                        'book': book,
                        'bet_type': bet_type,
                        'price': price,
                        'point': point,
                        'implied_prob': implied_prob(price) if price else None,
                        'snapshot_time': snapshot_ts,
                    })
    return pd.DataFrame(rows, columns=EMPTY_COLUMNS) if rows else pd.DataFrame(columns=EMPTY_COLUMNS)


def snapshot_odds(game_date=None, api_key=None) -> pd.DataFrame:
    """
    Fetch current MLB odds from TheOddsAPI and snapshot to disk.
    Returns DataFrame of all current lines.
    """
    api_key = api_key or os.getenv('ODDS_API_KEY', '')
    if not api_key:
        logger.warning("ODDS_API_KEY not set — returning empty odds DataFrame")
        update_freshness('odds')
        return pd.DataFrame(columns=EMPTY_COLUMNS)

    params = {
        'apiKey': api_key,
        'regions': 'us',
        'markets': 'h2h,spreads,totals',
        'oddsFormat': 'american',
        'dateFormat': 'iso',
    }

    try:
        resp = requests.get(ODDS_API_URL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.error(f"Odds API fetch failed: {e}")
        return pd.DataFrame(columns=EMPTY_COLUMNS)

    snapshot_ts = datetime.datetime.utcnow().isoformat()
    df = _parse_api_response(data, snapshot_ts)

    # Save snapshot
    os.makedirs(SNAPSHOTS_DIR, exist_ok=True)
    date_str = (game_date or datetime.date.today()).strftime('%Y-%m-%d') if hasattr(game_date, 'strftime') else str(game_date or datetime.date.today())
    ts_str = datetime.datetime.utcnow().strftime('%H%M%S')
    snap_path = os.path.join(SNAPSHOTS_DIR, f"{date_str}_{ts_str}.csv")
    df.to_csv(snap_path, index=False)
    logger.info(f"Odds snapshot saved: {snap_path} ({len(df)} rows)")

    # Detect new lines vs previous snapshot
    prev_df = load_previous_snapshot(game_date)
    if prev_df is not None and not prev_df.empty:
        new_lines = detect_new_lines(prev_df, df)
        if not new_lines.empty:
            logger.info(f"Detected {len(new_lines)} new line openings")
            for _, row in new_lines.iterrows():
                log_line_open_time(
                    game_id=row['game_id'],
                    bet_type=row['bet_type'],
                    book=row['book'],
                    odds=row['price'],
                    timestamp=snapshot_ts,
                    game_datetime=row.get('commence_time', ''),
                )

    update_freshness('odds')
    return df


def load_latest_snapshot(game_date=None) -> pd.DataFrame:
    """Load the most recent odds snapshot for a given date."""
    date_str = str(game_date or datetime.date.today())
    snapshots = sorted([
        f for f in os.listdir(SNAPSHOTS_DIR)
        if f.startswith(date_str) and f.endswith('.csv')
    ], reverse=True) if os.path.exists(SNAPSHOTS_DIR) else []
    if not snapshots:
        return pd.DataFrame(columns=EMPTY_COLUMNS)
    path = os.path.join(SNAPSHOTS_DIR, snapshots[0])
    return pd.read_csv(path)


def load_previous_snapshot(game_date=None) -> pd.DataFrame | None:
    """Load the second-most-recent snapshot for new-line detection."""
    date_str = str(game_date or datetime.date.today())
    snapshots = sorted([
        f for f in os.listdir(SNAPSHOTS_DIR)
        if f.startswith(date_str) and f.endswith('.csv')
    ], reverse=True) if os.path.exists(SNAPSHOTS_DIR) else []
    if len(snapshots) < 2:
        return None
    path = os.path.join(SNAPSHOTS_DIR, snapshots[1])
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# New-line detection
# ---------------------------------------------------------------------------

def detect_new_lines(prev_df: pd.DataFrame, curr_df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns rows in curr_df where (game_id, bet_type, book) was not in prev_df.
    These are newly-opened lines.
    """
    if prev_df is None or prev_df.empty:
        return curr_df
    key = ['game_id', 'bet_type', 'book']
    prev_keys = set(zip(prev_df['game_id'], prev_df['bet_type'], prev_df['book']))
    mask = curr_df.apply(
        lambda r: (r['game_id'], r['bet_type'], r['book']) not in prev_keys, axis=1
    )
    return curr_df[mask]


# ---------------------------------------------------------------------------
# Line open logging
# ---------------------------------------------------------------------------

def log_line_open_time(game_id, bet_type, book, odds, timestamp, game_datetime=''):
    """Append a newly-opened line to the daily line_open_log CSV."""
    os.makedirs(LINE_OPEN_DIR, exist_ok=True)
    date_str = str(datetime.date.today())
    log_path = os.path.join(LINE_OPEN_DIR, f"openings_{date_str}.csv")

    # Calculate hours_before_first_pitch
    hours_before = None
    try:
        if game_datetime:
            gdt = datetime.datetime.fromisoformat(str(game_datetime).replace('Z', '+00:00'))
            now = datetime.datetime.now(tz=datetime.timezone.utc)
            hours_before = round((gdt - now).total_seconds() / 3600, 2)
    except Exception:
        pass

    fieldnames = ['game_id', 'bet_type', 'book', 'opening_odds',
                  'open_timestamp', 'hours_before_first_pitch']
    row = {
        'game_id': game_id,
        'bet_type': bet_type,
        'book': book,
        'opening_odds': odds,
        'open_timestamp': timestamp,
        'hours_before_first_pitch': hours_before,
    }
    write_header = not os.path.exists(log_path)
    with open(log_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
