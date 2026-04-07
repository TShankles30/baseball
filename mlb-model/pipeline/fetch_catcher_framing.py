"""
Fetches catcher framing data from reference CSV or pybaseball Statcast.
"""
import sys
import logging
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, '..')
from pipeline.data_freshness import update_freshness, record_error

logger = logging.getLogger(__name__)

FRAMING_CSV = Path(__file__).resolve().parents[1] / 'data' / 'reference' / 'catcher_framing.csv'

FRAMING_COLS_REQUIRED = ['catcher_id', 'framing_runs_per_game', 'framing_runs_per_100_pitches']
FRAMING_COLS_OPTIONAL = ['catcher_name', 'team', 'season', 'pitches_caught', 'strike_rate_above_avg']

_framing_cache: Optional[pd.DataFrame] = None


def _load_from_csv() -> pd.DataFrame:
    if not FRAMING_CSV.exists():
        logger.warning("catcher_framing.csv not found at %s", FRAMING_CSV)
        return pd.DataFrame(columns=FRAMING_COLS_REQUIRED)
    df = pd.read_csv(FRAMING_CSV)
    missing = [c for c in FRAMING_COLS_REQUIRED if c not in df.columns]
    if missing:
        logger.warning("catcher_framing.csv missing columns: %s", missing)
    return df


def _fetch_from_statcast(season: int) -> pd.DataFrame:
    try:
        import pybaseball
        raw = pybaseball.statcast_catcher_framing(season)
        if raw is None or raw.empty:
            return pd.DataFrame()

        col_map = {
            'player_id': 'catcher_id',
            'player_name': 'catcher_name',
        }
        raw = raw.rename(columns=col_map)

        if 'framing_runs' in raw.columns and 'games' in raw.columns:
            raw['framing_runs_per_game'] = raw['framing_runs'] / raw['games'].replace(0, pd.NA)
        else:
            raw['framing_runs_per_game'] = pd.NA

        if 'framing_runs' in raw.columns and 'pitches_called' in raw.columns:
            raw['framing_runs_per_100_pitches'] = (
                raw['framing_runs'] / raw['pitches_called'].replace(0, pd.NA) * 100
            )
        else:
            raw['framing_runs_per_100_pitches'] = pd.NA

        raw['season'] = season
        return raw

    except Exception as e:
        logger.error("Failed to fetch Statcast catcher framing for season %d: %s", season, e)
        record_error('statcast', str(e))
        return pd.DataFrame()


def load_framing_data(season: Optional[int] = None, force_reload: bool = False) -> pd.DataFrame:
    global _framing_cache
    if _framing_cache is not None and not force_reload:
        return _framing_cache

    csv_df = _load_from_csv()

    if csv_df.empty:
        if season is None:
            season = date.today().year
        logger.info("CSV empty; fetching framing from Statcast for season %d", season)
        statcast_df = _fetch_from_statcast(season)
        if statcast_df.empty:
            _framing_cache = pd.DataFrame(columns=FRAMING_COLS_REQUIRED)
            return _framing_cache
        _framing_cache = statcast_df
    else:
        _framing_cache = csv_df

    update_freshness('statcast')
    return _framing_cache


def get_framing_for_catcher(catcher_id: int) -> Optional[dict]:
    df = load_framing_data()
    row = df[df['catcher_id'] == catcher_id]
    if row.empty:
        logger.debug("No framing data for catcher_id=%d", catcher_id)
        return None
    return row.iloc[0].to_dict()


def get_framing_for_catcher_name(name: str) -> Optional[dict]:
    df = load_framing_data()
    if 'catcher_name' not in df.columns:
        return None
    row = df[df['catcher_name'].str.lower() == name.lower()]
    if row.empty:
        return None
    return row.iloc[0].to_dict()


def enrich_games_with_framing(games_df: pd.DataFrame, lineups_df: pd.DataFrame) -> pd.DataFrame:
    framing_df = load_framing_data()
    if framing_df.empty:
        games_df['home_catcher_framing_per_game'] = 0.0
        games_df['away_catcher_framing_per_game'] = 0.0
        return games_df

    df = games_df.copy()
    df['home_catcher_framing_per_game'] = 0.0
    df['away_catcher_framing_per_game'] = 0.0

    if lineups_df.empty or 'game_pk' not in lineups_df.columns:
        return df

    for _, game in df.iterrows():
        game_lineup = lineups_df[lineups_df.get('game_pk', pd.Series()) == game.get('game_pk')]
        if game_lineup.empty:
            continue

        for side, col in [('home_lineup', 'home_catcher_framing_per_game'),
                           ('away_lineup', 'away_catcher_framing_per_game')]:
            lineup = game_lineup.iloc[0].get(side, [])
            catcher = next((p for p in lineup if p.get('position') == 'C'), None)
            if catcher:
                framing = get_framing_for_catcher(catcher.get('player_id', -1))
                if framing:
                    idx = df.index[df['game_pk'] == game.get('game_pk')]
                    df.loc[idx, col] = framing.get('framing_runs_per_game', 0.0)

    return df
