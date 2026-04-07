"""
Fetches Statcast data via pybaseball: xwOBA, barrel rate, whiff rate, chase rate, hard hit rate.
Groups by pitcher and batter.
"""
import sys
import logging
from datetime import date, datetime, timedelta
from typing import Optional, Tuple

import pandas as pd
import pybaseball

sys.path.insert(0, '..')
from config import OPENING_DAY, ROLLING_DAYS
from pipeline.data_freshness import update_freshness

logger = logging.getLogger(__name__)

STATCAST_BATTER_COLS = [
    'batter', 'game_date', 'estimated_woba_using_speedangle',
    'launch_speed', 'launch_angle', 'events', 'description',
    'type', 'zone',
]

STATCAST_PITCHER_COLS = [
    'pitcher', 'game_date', 'estimated_woba_using_speedangle',
    'launch_speed', 'events', 'description', 'type', 'zone',
    'release_speed', 'pfx_x', 'pfx_z',
]

BARREL_LAUNCH_ANGLE_MIN = 26
BARREL_LAUNCH_ANGLE_MAX = 30
BARREL_EXIT_VELO_MIN = 98

HARD_HIT_THRESHOLD = 95.0
WHIFF_DESCRIPTIONS = {'swinging_strike', 'swinging_strike_blocked', 'foul_tip'}
CHASE_ZONES = {11, 12, 13, 14}


def _opening_day(season: int) -> date:
    if season in OPENING_DAY:
        return datetime.strptime(OPENING_DAY[season], '%Y-%m-%d').date()
    return date(season, 3, 28)


def _clamp_start(start_dt: date, season: int) -> date:
    opening = _opening_day(season)
    if start_dt < opening:
        logger.debug("Clamping start date from %s to opening day %s", start_dt, opening)
        return opening
    return start_dt


def _is_barrel(row: pd.Series) -> bool:
    ev = row.get('launch_speed')
    la = row.get('launch_angle')
    if pd.isna(ev) or pd.isna(la):
        return False
    return ev >= BARREL_EXIT_VELO_MIN and BARREL_LAUNCH_ANGLE_MIN <= la <= BARREL_LAUNCH_ANGLE_MAX


def _aggregate_batter_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['is_swing'] = df['description'].isin({
        'hit_into_play', 'foul', 'foul_tip',
        'swinging_strike', 'swinging_strike_blocked',
    })
    df['is_whiff'] = df['description'].isin(WHIFF_DESCRIPTIONS)
    df['is_chase'] = (~df['zone'].between(1, 9)) & df['is_swing']
    df['is_hard_hit'] = df['launch_speed'] >= HARD_HIT_THRESHOLD
    df['is_barrel'] = df.apply(_is_barrel, axis=1)

    agg = df.groupby('batter').agg(
        xwoba=('estimated_woba_using_speedangle', 'mean'),
        swings=('is_swing', 'sum'),
        whiffs=('is_whiff', 'sum'),
        chases=('is_chase', 'sum'),
        pitches_outside_zone=('zone', lambda z: (~z.between(1, 9)).sum()),
        hard_hits=('is_hard_hit', 'sum'),
        batted_balls=('launch_speed', lambda s: s.notna().sum()),
        barrels=('is_barrel', 'sum'),
        pitches_seen=('description', 'count'),
    ).reset_index()

    agg['whiff_rate'] = agg['whiffs'] / agg['swings'].replace(0, pd.NA)
    agg['chase_rate'] = agg['chases'] / agg['pitches_outside_zone'].replace(0, pd.NA)
    agg['hard_hit_rate'] = agg['hard_hits'] / agg['batted_balls'].replace(0, pd.NA)
    agg['barrel_rate'] = agg['barrels'] / agg['batted_balls'].replace(0, pd.NA)

    return agg[[
        'batter', 'xwoba', 'whiff_rate', 'chase_rate', 'hard_hit_rate', 'barrel_rate',
    ]]


def _aggregate_pitcher_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['is_swing'] = df['description'].isin({
        'hit_into_play', 'foul', 'foul_tip',
        'swinging_strike', 'swinging_strike_blocked',
    })
    df['is_whiff'] = df['description'].isin(WHIFF_DESCRIPTIONS)
    df['is_chase'] = (~df['zone'].between(1, 9)) & df['is_swing']
    df['is_hard_hit'] = df['launch_speed'] >= HARD_HIT_THRESHOLD
    df['is_barrel'] = df.apply(_is_barrel, axis=1)

    agg = df.groupby('pitcher').agg(
        xwoba_against=('estimated_woba_using_speedangle', 'mean'),
        swings_induced=('is_swing', 'sum'),
        whiffs_induced=('is_whiff', 'sum'),
        chases_induced=('is_chase', 'sum'),
        pitches_outside_zone=('zone', lambda z: (~z.between(1, 9)).sum()),
        hard_hits_allowed=('is_hard_hit', 'sum'),
        batted_balls=('launch_speed', lambda s: s.notna().sum()),
        barrels_allowed=('is_barrel', 'sum'),
        pitches_thrown=('description', 'count'),
    ).reset_index()

    agg['whiff_rate'] = agg['whiffs_induced'] / agg['swings_induced'].replace(0, pd.NA)
    agg['chase_rate'] = agg['chases_induced'] / agg['pitches_outside_zone'].replace(0, pd.NA)
    agg['hard_hit_rate'] = agg['hard_hits_allowed'] / agg['batted_balls'].replace(0, pd.NA)
    agg['barrel_rate'] = agg['barrels_allowed'] / agg['batted_balls'].replace(0, pd.NA)

    return agg[[
        'pitcher', 'xwoba_against', 'whiff_rate', 'chase_rate', 'hard_hit_rate', 'barrel_rate',
    ]]


def fetch_statcast_range(start_dt: date, end_dt: date) -> Tuple[pd.DataFrame, pd.DataFrame]:
    season = start_dt.year
    start_dt = _clamp_start(start_dt, season)

    start_str = start_dt.strftime('%Y-%m-%d')
    end_str = end_dt.strftime('%Y-%m-%d')

    logger.info("Fetching Statcast from %s to %s", start_str, end_str)

    try:
        pybaseball.cache.enable()
    except Exception:
        pass

    raw = pybaseball.statcast(start_dt=start_str, end_dt=end_str)

    if raw is None or raw.empty:
        logger.warning("No Statcast data returned for %s to %s", start_str, end_str)
        return pd.DataFrame(), pd.DataFrame()

    batter_df = _aggregate_batter_metrics(raw) if 'batter' in raw.columns else pd.DataFrame()
    pitcher_df = _aggregate_pitcher_metrics(raw) if 'pitcher' in raw.columns else pd.DataFrame()

    update_freshness('statcast')
    return batter_df, pitcher_df


def fetch_statcast_rolling(target_date: Optional[date] = None, days: int = ROLLING_DAYS) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if target_date is None:
        target_date = date.today()
    start_dt = target_date - timedelta(days=days)
    return fetch_statcast_range(start_dt, target_date)


def fetch_statcast_season(season: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    opening = _opening_day(season)
    end = date(season, 10, 31)
    return fetch_statcast_range(opening, end)
