"""
Fetches public betting percentages.
Primary: TheOddsAPI (paid) and Sports Insights (paid).
Falls back to placeholder structure for development/paper trading.

To activate live data:
  - TheOddsAPI: set env var ODDS_API_KEY and ODDS_API_PUBLIC_URL
  - Sports Insights: set env var SPORTS_INSIGHTS_API_KEY
"""
import sys
import logging
import os
from datetime import date, datetime
from typing import Optional, List

import pandas as pd
import requests

logger = logging.getLogger(__name__)

ODDS_API_KEY = os.getenv('ODDS_API_KEY', '')
ODDS_API_BASE = os.getenv('ODDS_API_BASE', 'https://api.the-odds-api.com/v4')
SPORTS_INSIGHTS_KEY = os.getenv('SPORTS_INSIGHTS_API_KEY', '')
SPORTS_INSIGHTS_BASE = 'https://sportsdataapi.com/api/v1'

ODDS_API_TIMEOUT = 15
PUBLIC_BET_SPORT = 'baseball_mlb'


def _get_theOddsAPI(endpoint: str, params: dict) -> Optional[dict]:
    if not ODDS_API_KEY:
        logger.debug("ODDS_API_KEY not set; skipping TheOddsAPI public betting fetch.")
        return None
    url = f"{ODDS_API_BASE}/{endpoint}"
    params['apiKey'] = ODDS_API_KEY
    try:
        resp = requests.get(url, params=params, timeout=ODDS_API_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except requests.HTTPError as e:
        logger.error("TheOddsAPI error %s: %s", resp.status_code, e)
        return None
    except Exception as e:
        logger.error("TheOddsAPI request failed: %s", e)
        return None


def _get_sports_insights(endpoint: str, params: dict) -> Optional[dict]:
    if not SPORTS_INSIGHTS_KEY:
        logger.debug("SPORTS_INSIGHTS_API_KEY not set; skipping Sports Insights fetch.")
        return None
    url = f"{SPORTS_INSIGHTS_BASE}/{endpoint}"
    params['apiKey'] = SPORTS_INSIGHTS_KEY
    try:
        resp = requests.get(url, params=params, timeout=ODDS_API_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.error("Sports Insights request failed: %s", e)
        return None


def _fetch_public_pcts_from_theOddsAPI(target_date: date) -> List[dict]:
    data = _get_theOddsAPI(
        f"sports/{PUBLIC_BET_SPORT}/odds",
        params={
            'regions': 'us',
            'markets': 'h2h,totals',
            'date': target_date.isoformat(),
        }
    )
    if not data:
        return []

    rows = []
    for event in data:
        game_id = event.get('id', '')
        home = event.get('home_team', '')
        away = event.get('away_team', '')

        rows.append({
            'game_id': game_id,
            'home_team': home,
            'away_team': away,
            'bet_type': 'ml',
            'public_pct_home': None,
            'public_pct_over': None,
            'source': 'theOddsAPI',
            'note': 'TheOddsAPI free tier does not include public betting percentages; upgrade to premium.',
        })

    return rows


def _fetch_public_pcts_from_sports_insights(target_date: date) -> List[dict]:
    data = _get_sports_insights(
        'mlb/public-bets',
        params={'date': target_date.isoformat()}
    )
    if not data:
        return []

    rows = []
    for game in data.get('games', []):
        rows.append({
            'game_id': game.get('game_id', ''),
            'home_team': game.get('home_team', ''),
            'away_team': game.get('away_team', ''),
            'bet_type': 'ml',
            'public_pct_home': game.get('home_ml_pct'),
            'public_pct_over': game.get('over_pct'),
            'source': 'sports_insights',
            'note': '',
        })

    return rows


def _placeholder_public_pcts(games_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, game in games_df.iterrows():
        for bet_type in ('ml', 'total', 'rl'):
            rows.append({
                'game_id': game.get('game_id', ''),
                'home_team': game.get('home_team', ''),
                'away_team': game.get('away_team', ''),
                'bet_type': bet_type,
                'public_pct_home': None,
                'public_pct_over': None,
                'source': 'placeholder',
                'note': 'Set ODDS_API_KEY or SPORTS_INSIGHTS_API_KEY to enable live public betting data.',
            })
    return pd.DataFrame(rows)


def fetch_public_betting(
    target_date: Optional[date] = None,
    games_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    if target_date is None:
        target_date = date.today()

    rows: List[dict] = []

    si_rows = _fetch_public_pcts_from_sports_insights(target_date)
    if si_rows:
        rows.extend(si_rows)

    if not rows:
        api_rows = _fetch_public_pcts_from_theOddsAPI(target_date)
        if api_rows:
            rows.extend(api_rows)

    if not rows:
        if games_df is not None and not games_df.empty:
            return _placeholder_public_pcts(games_df)
        logger.info("No public betting data available; returning empty DataFrame.")
        return pd.DataFrame(columns=[
            'game_id', 'home_team', 'away_team', 'bet_type',
            'public_pct_home', 'public_pct_over', 'source', 'note'
        ])

    return pd.DataFrame(rows)
