"""
Loads and serves park factor data from stadiums.csv reference file.
Cached heavily as annual data.
"""
import sys
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

STADIUMS_CSV = Path(__file__).resolve().parents[1] / 'data' / 'reference' / 'stadiums.csv'
COORS_FIELD_VENUE = 'Coors Field'
COORS_TEAM = 'COL'

HITTERS_PARK_RUN_FACTOR_THRESHOLD = 105
PITCHERS_PARK_RUN_FACTOR_THRESHOLD = 95

_park_factors_cache: Optional[pd.DataFrame] = None


def _load_raw() -> pd.DataFrame:
    if not STADIUMS_CSV.exists():
        logger.warning("stadiums.csv not found at %s; returning empty park factors.", STADIUMS_CSV)
        return pd.DataFrame(columns=[
            'team', 'venue', 'lat', 'lon',
            'park_run_factor', 'park_hr_factor', 'park_hits_factor',
            'orientation_deg',
        ])
    return pd.read_csv(STADIUMS_CSV)


def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if 'park_run_factor' not in df.columns:
        df['park_run_factor'] = 100.0
    if 'park_hr_factor' not in df.columns:
        df['park_hr_factor'] = 100.0
    if 'park_hits_factor' not in df.columns:
        df['park_hits_factor'] = 100.0

    df['is_hitters_park'] = df['park_run_factor'] >= HITTERS_PARK_RUN_FACTOR_THRESHOLD
    df['is_pitchers_park'] = df['park_run_factor'] <= PITCHERS_PARK_RUN_FACTOR_THRESHOLD

    if 'venue' in df.columns:
        df['is_coors'] = df['venue'] == COORS_FIELD_VENUE
    elif 'team' in df.columns:
        df['is_coors'] = df['team'] == COORS_TEAM
    else:
        df['is_coors'] = False

    return df


def load_park_factors(force_reload: bool = False) -> pd.DataFrame:
    global _park_factors_cache
    if _park_factors_cache is not None and not force_reload:
        return _park_factors_cache
    raw = _load_raw()
    _park_factors_cache = _enrich(raw)
    return _park_factors_cache


def get_park_factors_for_team(team: str) -> Optional[dict]:
    df = load_park_factors()
    row = df[df['team'] == team]
    if row.empty:
        logger.warning("No park factors found for team=%s", team)
        return None
    return row.iloc[0].to_dict()


def get_park_factors_for_venue(venue: str) -> Optional[dict]:
    df = load_park_factors()
    row = df[df['venue'] == venue]
    if row.empty:
        logger.warning("No park factors found for venue=%s", venue)
        return None
    return row.iloc[0].to_dict()


def get_park_run_factor(team: str) -> float:
    pf = get_park_factors_for_team(team)
    if pf is None:
        return 100.0
    return float(pf.get('park_run_factor', 100.0))


def enrich_games_with_park_factors(games_df: pd.DataFrame) -> pd.DataFrame:
    df = games_df.copy()
    park_df = load_park_factors()

    park_cols = ['team', 'park_run_factor', 'park_hr_factor', 'park_hits_factor',
                 'is_hitters_park', 'is_pitchers_park', 'is_coors']
    avail_cols = [c for c in park_cols if c in park_df.columns]

    merged = df.merge(
        park_df[avail_cols].rename(columns={'team': 'home_team'}),
        on='home_team',
        how='left',
    )

    for col in ['park_run_factor', 'park_hr_factor', 'park_hits_factor']:
        if col in merged.columns:
            merged[col] = merged[col].fillna(100.0)

    for col in ['is_hitters_park', 'is_pitchers_park', 'is_coors']:
        if col in merged.columns:
            merged[col] = merged[col].fillna(False)

    return merged
