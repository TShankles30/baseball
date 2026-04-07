"""
Fetches team batting and pitcher stats from FanGraphs via pybaseball.
Applies era-segmented recency weighting.
"""
import sys
import logging
from typing import List, Optional

import numpy as np
import pandas as pd
import pybaseball

sys.path.insert(0, '..')
from config import (
    PRE_RULE_CHANGE_SEASONS, POST_RULE_CHANGE_SEASONS,
    RECENCY_WEIGHT_POST, RECENCY_WEIGHT_PRE,
    MIN_PITCHER_IP,
)
from pipeline.data_freshness import update_freshness

logger = logging.getLogger(__name__)

BATTING_COLS = ['Name', 'Team', 'Season', 'wRC+', 'ISO', 'BABIP', 'LOB%', 'PA', 'AVG', 'OBP', 'SLG']
PITCHING_COLS = ['Name', 'Team', 'Season', 'xFIP', 'K-BB%', 'WHIP', 'IP', 'ERA', 'FIP', 'GB%']


def _era_weight(season: int) -> float:
    if season in POST_RULE_CHANGE_SEASONS:
        return RECENCY_WEIGHT_POST
    if season in PRE_RULE_CHANGE_SEASONS:
        return RECENCY_WEIGHT_PRE
    return 1.0


def _fetch_batting_season(season: int) -> pd.DataFrame:
    try:
        df = pybaseball.batting_stats(season, qual=50)
        df['Season'] = season
        df['era_weight'] = _era_weight(season)
        avail = [c for c in BATTING_COLS if c in df.columns]
        return df[avail + ['era_weight']].copy()
    except Exception as e:
        logger.error("Failed to fetch batting stats for season %d: %s", season, e)
        return pd.DataFrame()


def _fetch_pitching_season(season: int) -> pd.DataFrame:
    try:
        df = pybaseball.pitching_stats(season, qual=1)
        df['Season'] = season
        df['era_weight'] = _era_weight(season)
        df['sample_size_ok'] = df['IP'] >= MIN_PITCHER_IP
        avail = [c for c in PITCHING_COLS if c in df.columns]
        return df[avail + ['era_weight', 'sample_size_ok']].copy()
    except Exception as e:
        logger.error("Failed to fetch pitching stats for season %d: %s", season, e)
        return pd.DataFrame()


def _weighted_mean(group: pd.DataFrame, col: str, weight_col: str = 'era_weight') -> float:
    valid = group[[col, weight_col]].dropna()
    if valid.empty:
        return np.nan
    return np.average(valid[col], weights=valid[weight_col])


def fetch_team_batting_stats(seasons: Optional[List[int]] = None) -> pd.DataFrame:
    if seasons is None:
        seasons = PRE_RULE_CHANGE_SEASONS + POST_RULE_CHANGE_SEASONS

    frames = [_fetch_batting_season(s) for s in seasons]
    raw = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    if raw.empty:
        logger.warning("No batting stats retrieved.")
        return pd.DataFrame()

    numeric_cols = ['wRC+', 'ISO', 'BABIP', 'LOB%']
    agg = {}
    for col in numeric_cols:
        if col in raw.columns:
            agg[col] = lambda grp, c=col: _weighted_mean(grp, c)

    if 'Team' not in raw.columns:
        logger.warning("Team column missing from batting stats.")
        return raw

    result = (
        raw.groupby('Team')
        .apply(lambda grp: pd.Series({
            col: _weighted_mean(grp, col) for col in numeric_cols if col in grp.columns
        }))
        .reset_index()
    )

    update_freshness('fangraphs_xfip')
    return result


def fetch_pitcher_stats(seasons: Optional[List[int]] = None) -> pd.DataFrame:
    if seasons is None:
        seasons = PRE_RULE_CHANGE_SEASONS + POST_RULE_CHANGE_SEASONS

    frames = [_fetch_pitching_season(s) for s in seasons]
    raw = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    if raw.empty:
        logger.warning("No pitching stats retrieved.")
        return pd.DataFrame()

    numeric_cols = ['xFIP', 'K-BB%', 'WHIP', 'ERA', 'FIP', 'GB%']

    if 'Name' not in raw.columns:
        return raw

    result = (
        raw.groupby('Name')
        .apply(lambda grp: pd.Series({
            'total_ip': grp['IP'].sum() if 'IP' in grp.columns else np.nan,
            'sample_size_ok': (grp['IP'].sum() >= MIN_PITCHER_IP) if 'IP' in grp.columns else False,
            **{col: _weighted_mean(grp, col) for col in numeric_cols if col in grp.columns}
        }))
        .reset_index()
    )

    result['xfip_flag_low_sample'] = ~result['sample_size_ok']

    update_freshness('fangraphs_xfip')
    return result


def fetch_pitcher_stats_single_season(season: int) -> pd.DataFrame:
    df = _fetch_pitching_season(season)
    if df.empty:
        return df
    df['xfip_flag_low_sample'] = ~df.get('sample_size_ok', pd.Series(True, index=df.index))
    update_freshness('fangraphs_xfip')
    return df


def fetch_batting_splits_by_handedness(season: int) -> pd.DataFrame:
    try:
        vs_lhp = pybaseball.batting_stats_bref(season)
        return vs_lhp
    except Exception as e:
        logger.error("Failed to fetch batting splits for %d: %s", season, e)
        return pd.DataFrame()
