"""
Master feature builder for MLB model.
Orchestrates all individual feature modules into a single flat feature dict per game.
"""
from __future__ import annotations
import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SEPTEMBER_RELIABILITY_DISCOUNT

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CI widening
# ---------------------------------------------------------------------------

def compute_ci_widening_factor(*widening_factors):
    """
    Returns the MAXIMUM of all provided widening factors.
    Takes max (not product) to prevent runaway widening when multiple signals stack.

    Examples:
        compute_ci_widening_factor(1.3, 1.5, 1.25) → 1.5
        compute_ci_widening_factor(1.0, 1.0)       → 1.0
    """
    valid = [f for f in widening_factors if f is not None and f > 0]
    return max(valid) if valid else 1.0


# ---------------------------------------------------------------------------
# Safe feature import helpers
# ---------------------------------------------------------------------------

def _safe(fn, *args, default=None, label=''):
    """Call fn(*args); on any exception return default and log a warning."""
    try:
        return fn(*args)
    except Exception as exc:
        logger.warning(f"Feature step '{label}' failed: {exc}")
        return default


# ---------------------------------------------------------------------------
# Master builder
# ---------------------------------------------------------------------------

def build_game_features(
    game_row,
    stats_df=None,
    statcast_df=None,
    lineups=None,
    injuries=None,
    umpires_df=None,
    weather_dict=None,
    park_factors_df=None,
    framing_df=None,
    pitch_log_df=None,
    trade_log_df=None,
    schedule_df=None,
    hfa_df=None,
):
    """
    Build the full flat feature dict for a single game.

    Parameters
    ----------
    game_row : dict or pd.Series – must contain at minimum:
        game_id, game_date, game_datetime, home_team, away_team, season,
        is_doubleheader, game_number, venue
    All other args are optional DataFrames/dicts from pipeline modules.

    Returns
    -------
    dict with all model features plus:
        data_as_of : dict of last-updated timestamps per source
        any_critical_data_stale : bool
        stale_data_ci_penalty : float (1.0 or 1.25)
        ci_widening_factor : float (max across all widening signals)
    """
    if isinstance(game_row, pd.Series):
        game_row = game_row.to_dict()

    features: dict = {}
    game_id   = game_row.get('game_id', '')
    home_team = game_row.get('home_team', '')
    away_team = game_row.get('away_team', '')
    season    = int(game_row.get('season', 2024))
    game_dt   = game_row.get('game_datetime')
    venue     = game_row.get('venue', '')

    # ── Era features ─────────────────────────────────────────────────────────
    try:
        from features.era_features import get_era_features
        era = get_era_features(season)
        features.update(era)
    except Exception as e:
        logger.warning(f"era_features failed: {e}")
        features.update({'is_post_rule_change': 1, 'is_2021_dead_ball': 0, 'is_2022_dead_ball': 0})

    # ── Double-header features ────────────────────────────────────────────────
    try:
        from features.doubleheader_features import compute_dh_features
        dh = compute_dh_features(game_row)
        features.update(dh)
    except Exception as e:
        logger.warning(f"dh_features failed: {e}")
        features.update({'is_doubleheader': 0, 'game_number': 1,
                         'is_seven_inning_game': 0, 'innings_scale_factor': 1.0,
                         'game2_bullpen_depletion': 0})

    # ── Park features ─────────────────────────────────────────────────────────
    try:
        from features.park_features import get_park_features
        park = get_park_features(venue, park_factors_df)
        features.update(park)
    except Exception as e:
        logger.warning(f"park_features failed: {e}")
        features.update({'park_run_factor': 1.0, 'park_hr_factor': 1.0,
                         'park_hits_factor': 1.0, 'is_hitters_park': 0,
                         'is_pitchers_park': 0, 'is_coors': 0})

    # ── Game time features ────────────────────────────────────────────────────
    try:
        from features.game_time_features import compute_game_time_features
        gt = compute_game_time_features(game_dt)
        features.update(gt)
    except Exception as e:
        logger.warning(f"game_time_features failed: {e}")
        features.update({'is_day_game': 0, 'game_hour_local': 19, 'month': 6,
                         'day_of_week': 1, 'is_weekend': 0, 'is_september': 0,
                         'is_getaway_day': 0})

    # ── Lineup-based features ─────────────────────────────────────────────────
    home_sp_id = None
    away_sp_id = None
    home_sp_hand = 'R'
    away_sp_hand = 'R'
    home_catcher_id = None
    away_catcher_id = None
    is_opener_home = 0
    is_opener_away = 0

    if lineups:
        home_lineup = lineups.get(game_id, {}).get('home', {})
        away_lineup = lineups.get(game_id, {}).get('away', {})
        home_sp_id    = home_lineup.get('sp_id')
        away_sp_id    = away_lineup.get('sp_id')
        home_sp_hand  = home_lineup.get('sp_hand', 'R')
        away_sp_hand  = away_lineup.get('sp_hand', 'R')
        home_catcher_id = home_lineup.get('catcher_id')
        away_catcher_id = away_lineup.get('catcher_id')

    # ── Opener detection ──────────────────────────────────────────────────────
    home_opener_ci = 1.0
    away_opener_ci = 1.0
    try:
        from features.opener_detection import detect_opener
        if home_sp_id and pitch_log_df is not None and stats_df is not None:
            ho = detect_opener(home_sp_id, pitch_log_df, stats_df)
            is_opener_home = int(ho['is_opener'])
            home_opener_ci = ho['ci_widening_factor']
        if away_sp_id and pitch_log_df is not None and stats_df is not None:
            ao = detect_opener(away_sp_id, pitch_log_df, stats_df)
            is_opener_away = int(ao['is_opener'])
            away_opener_ci = ao['ci_widening_factor']
    except Exception as e:
        logger.warning(f"opener_detection failed: {e}")

    features['is_opener_home'] = is_opener_home
    features['is_opener_away'] = is_opener_away

    # ── Call-up features ──────────────────────────────────────────────────────
    home_callup_ci = 1.0
    away_callup_ci = 1.0
    try:
        from features.callup_features import compute_callup_features
        if home_sp_id and stats_df is not None:
            hc = compute_callup_features(home_sp_id, stats_df)
            features['home_sp_is_fresh_callup']     = int(hc['is_fresh_callup'])
            features['home_sp_sample_size_flag']    = int(hc['sample_size_flag'])
            features['home_sp_callup_ci_widening']  = hc['ci_widening_factor']
            home_callup_ci = hc['ci_widening_factor']
        if away_sp_id and stats_df is not None:
            ac = compute_callup_features(away_sp_id, stats_df)
            features['away_sp_is_fresh_callup']     = int(ac['is_fresh_callup'])
            features['away_sp_sample_size_flag']    = int(ac['sample_size_flag'])
            features['away_sp_callup_ci_widening']  = ac['ci_widening_factor']
            away_callup_ci = ac['ci_widening_factor']
    except Exception as e:
        logger.warning(f"callup_features failed: {e}")
        features.setdefault('home_sp_is_fresh_callup', 0)
        features.setdefault('away_sp_is_fresh_callup', 0)
        features.setdefault('home_sp_sample_size_flag', 0)
        features.setdefault('away_sp_sample_size_flag', 0)
        features.setdefault('home_sp_callup_ci_widening', 1.0)
        features.setdefault('away_sp_callup_ci_widening', 1.0)

    # ── Pitcher metrics ───────────────────────────────────────────────────────
    try:
        from features.pitcher_metrics import effective_xfip
        from features.catcher_features import get_catcher_features
        home_framing = 0.0
        away_framing = 0.0
        if framing_df is not None:
            if home_catcher_id:
                hfr = get_catcher_features(home_catcher_id, framing_df)
                home_framing = hfr.get('framing_runs_per_game', 0.0)
                features['home_catcher_framing_runs_per_game'] = home_framing
            if away_catcher_id:
                afr = get_catcher_features(away_catcher_id, framing_df)
                away_framing = afr.get('framing_runs_per_game', 0.0)
                features['away_catcher_framing_runs_per_game'] = away_framing

        park_rf = features.get('park_run_factor', 1.0)
        if stats_df is not None and home_sp_id:
            sp_row = stats_df[stats_df['pitcher_id'] == home_sp_id]
            if not sp_row.empty:
                raw_xfip = float(sp_row.iloc[0].get('xfip', 4.20))
                features['home_sp_effective_xfip'] = effective_xfip(raw_xfip, home_framing, park_rf)
                features['home_sp_k_minus_bb'] = float(sp_row.iloc[0].get('k_minus_bb', 0.0))
        if stats_df is not None and away_sp_id:
            sp_row = stats_df[stats_df['pitcher_id'] == away_sp_id]
            if not sp_row.empty:
                raw_xfip = float(sp_row.iloc[0].get('xfip', 4.20))
                features['away_sp_effective_xfip'] = effective_xfip(raw_xfip, away_framing, park_rf)
                features['away_sp_k_minus_bb'] = float(sp_row.iloc[0].get('k_minus_bb', 0.0))
    except Exception as e:
        logger.warning(f"pitcher_metrics failed: {e}")

    features.setdefault('home_sp_effective_xfip', 4.20)
    features.setdefault('away_sp_effective_xfip', 4.20)
    features.setdefault('home_sp_k_minus_bb', 0.0)
    features.setdefault('away_sp_k_minus_bb', 0.0)
    features.setdefault('home_catcher_framing_runs_per_game', 0.0)
    features.setdefault('away_catcher_framing_runs_per_game', 0.0)

    # framing advantage
    features['framing_advantage_home'] = (
        features['home_catcher_framing_runs_per_game']
        - features['away_catcher_framing_runs_per_game']
    )

    # xFIP diff
    features['sp_xfip_diff'] = (
        features['away_sp_effective_xfip'] - features['home_sp_effective_xfip']
    )

    # ── Pitcher fatigue ───────────────────────────────────────────────────────
    try:
        from features.pitcher_fatigue import compute_fatigue_features
        game_date = game_row.get('game_date')
        if pitch_log_df is not None and home_sp_id:
            hf = compute_fatigue_features(pitch_log_df, home_sp_id, game_date)
            features['home_sp_last_start_pitches'] = hf.get('last_start_pitches', 0)
            features['home_sp_stress_index_last']  = hf.get('stress_index_last', 0.0)
        if pitch_log_df is not None and away_sp_id:
            af = compute_fatigue_features(pitch_log_df, away_sp_id, game_date)
            features['away_sp_last_start_pitches'] = af.get('last_start_pitches', 0)
            features['away_sp_stress_index_last']  = af.get('stress_index_last', 0.0)
    except Exception as e:
        logger.warning(f"pitcher_fatigue failed: {e}")

    features.setdefault('home_sp_last_start_pitches', 0)
    features.setdefault('away_sp_last_start_pitches', 0)
    features.setdefault('home_sp_stress_index_last', 0.0)
    features.setdefault('away_sp_stress_index_last', 0.0)

    # ── Bullpen availability ──────────────────────────────────────────────────
    try:
        from features.bullpen_availability import compute_bullpen_availability
        game_date = game_row.get('game_date')
        if pitch_log_df is not None:
            hb = compute_bullpen_availability(pitch_log_df, home_team, game_date)
            ab = compute_bullpen_availability(pitch_log_df, away_team, game_date)
            for key, val in hb.items():
                features[f'home_{key}'] = val
            for key, val in ab.items():
                features[f'away_{key}'] = val
    except Exception as e:
        logger.warning(f"bullpen_availability failed: {e}")

    features.setdefault('home_effective_bullpen_xfip', 4.20)
    features.setdefault('away_effective_bullpen_xfip', 4.20)
    features.setdefault('home_bullpen_depth_score', 0.7)
    features.setdefault('away_bullpen_depth_score', 0.7)
    features.setdefault('home_closer_available', 1)
    features.setdefault('away_closer_available', 1)
    features.setdefault('home_bullpen_warning', 0)
    features.setdefault('away_bullpen_warning', 0)

    # ── Statcast features ─────────────────────────────────────────────────────
    try:
        from features.statcast_features import compute_statcast_features
        if statcast_df is not None:
            hs = compute_statcast_features(statcast_df, home_team, away_sp_hand)
            as_ = compute_statcast_features(statcast_df, away_team, home_sp_hand)
            for key, val in hs.items():
                features[f'home_{key}'] = val
            for key, val in as_.items():
                features[f'away_{key}'] = val
    except Exception as e:
        logger.warning(f"statcast_features failed: {e}")

    features.setdefault('home_xwOBA', 0.320)
    features.setdefault('away_xwOBA', 0.320)
    features.setdefault('home_barrel_rate', 0.075)
    features.setdefault('away_barrel_rate', 0.075)
    features.setdefault('home_hard_hit_rate', 0.38)
    features.setdefault('away_hard_hit_rate', 0.38)
    features.setdefault('home_babip_luck', 0.0)
    features.setdefault('away_babip_luck', 0.0)
    features.setdefault('home_lob_pct_luck', 0.0)
    features.setdefault('away_lob_pct_luck', 0.0)

    features['xwOBA_diff'] = features.get('home_xwOBA', 0.32) - features.get('away_xwOBA', 0.32)
    features['barrel_rate_diff'] = features.get('home_barrel_rate', 0.075) - features.get('away_barrel_rate', 0.075)

    # ── wRC+ matchup ──────────────────────────────────────────────────────────
    try:
        from features.matchup import platoon_adjusted_wrc
        if lineups and stats_df is not None:
            home_lineup_obj = lineups.get(game_id, {}).get('home', {})
            away_lineup_obj = lineups.get(game_id, {}).get('away', {})
            home_lineup_list = home_lineup_obj.get('lineup', [])
            away_lineup_list = away_lineup_obj.get('lineup', [])
            if home_lineup_list:
                features['home_wrc_vs_hand'] = platoon_adjusted_wrc(home_lineup_list, away_sp_hand, stats_df)
            if away_lineup_list:
                features['away_wrc_vs_hand'] = platoon_adjusted_wrc(away_lineup_list, home_sp_hand, stats_df)
    except Exception as e:
        logger.warning(f"matchup failed: {e}")

    features.setdefault('home_wrc_vs_hand', 100.0)
    features.setdefault('away_wrc_vs_hand', 100.0)
    features['wrc_matchup_diff'] = features['home_wrc_vs_hand'] - features['away_wrc_vs_hand']

    # ── Platoon advantage ─────────────────────────────────────────────────────
    try:
        from features.platoon import team_platoon_advantage
        if lineups and stats_df is not None:
            home_lineup_obj = lineups.get(game_id, {}).get('home', {})
            away_lineup_obj = lineups.get(game_id, {}).get('away', {})
            home_lineup_list = home_lineup_obj.get('lineup', [])
            away_lineup_list = away_lineup_obj.get('lineup', [])
            if home_lineup_list:
                features['home_platoon_advantage'] = team_platoon_advantage(home_lineup_list, away_sp_hand, stats_df)
            if away_lineup_list:
                features['away_platoon_advantage'] = team_platoon_advantage(away_lineup_list, home_sp_hand, stats_df)
    except Exception as e:
        logger.warning(f"platoon failed: {e}")

    features.setdefault('home_platoon_advantage', 0.0)
    features.setdefault('away_platoon_advantage', 0.0)

    # ── Umpire features ───────────────────────────────────────────────────────
    try:
        from features.umpire_features import get_ump_features
        if umpires_df is not None:
            ump_row = umpires_df[umpires_df['game_id'] == game_id]
            if not ump_row.empty:
                ump_name = ump_row.iloc[0].get('home_plate_ump', '')
                ump_feats = get_ump_features(ump_name, umpires_df, None)
                features.update(ump_feats)
    except Exception as e:
        logger.warning(f"umpire_features failed: {e}")

    features.setdefault('ump_run_environment_factor', 1.0)
    features.setdefault('ump_k_rate_boost', 0.0)
    features.setdefault('ump_over_hit_rate', 0.5)
    features.setdefault('crew_check_swing_call_rate', 0.5)
    features.setdefault('crew_consistency_score', 0.7)

    # ── Weather features ──────────────────────────────────────────────────────
    try:
        if weather_dict:
            w = weather_dict.get(game_id, {})
            features['temperature_f']      = w.get('temperature_f', 72.0)
            features['wind_speed_mph']     = w.get('wind_speed_mph', 5.0)
            features['wind_direction_deg'] = w.get('wind_direction_deg', 0.0)
            features['wind_out']           = int(w.get('wind_out', False))
            features['precipitation_prob'] = w.get('precipitation_prob', 0.0)
    except Exception as e:
        logger.warning(f"weather_dict lookup failed: {e}")

    features.setdefault('temperature_f', 72.0)
    features.setdefault('wind_speed_mph', 5.0)
    features.setdefault('wind_direction_deg', 0.0)
    features.setdefault('wind_out', 0)
    features.setdefault('precipitation_prob', 0.0)

    # ── Travel features ───────────────────────────────────────────────────────
    try:
        from features.travel_features import compute_travel_features
        game_date = game_row.get('game_date')
        tf = compute_travel_features(home_team, away_team, game_date, schedule_df)
        features.update(tf)
    except Exception as e:
        logger.warning(f"travel_features failed: {e}")

    features.setdefault('timezone_diff', 0)
    features.setdefault('is_west_coast_early_start', 0)
    features.setdefault('away_cumulative_road_days', 0)
    features.setdefault('is_red_eye_risk', 0)
    features.setdefault('rest_days_home', 1)
    features.setdefault('rest_days_away', 1)
    features.setdefault('is_home_back_to_back', 0)
    features.setdefault('is_away_back_to_back', 0)

    # ── HFA ───────────────────────────────────────────────────────────────────
    try:
        from features.home_field_advantage import get_hfa
        hfa = get_hfa(home_team, hfa_df)
        features['home_hfa_runs_per_game'] = hfa.get('home_hfa_runs_per_game', 0.15)
    except Exception as e:
        logger.warning(f"hfa failed: {e}")
        features.setdefault('home_hfa_runs_per_game', 0.15)

    # ── Trade instability ─────────────────────────────────────────────────────
    home_trade_ci = 1.0
    away_trade_ci = 1.0
    try:
        from features.trade_features import compute_trade_features
        game_date = game_row.get('game_date')
        tf = compute_trade_features(home_team, away_team, game_date, trade_log_df)
        features['home_trade_instability']  = int(tf.get('home_trade_instability', False))
        features['away_trade_instability']  = int(tf.get('away_trade_instability', False))
        home_trade_ci = tf.get('home_ci_widening_factor', 1.0)
        away_trade_ci = tf.get('away_ci_widening_factor', 1.0)
        features['home_ci_widening_factor'] = home_trade_ci
        features['away_ci_widening_factor'] = away_trade_ci
    except Exception as e:
        logger.warning(f"trade_features failed: {e}")
        features.setdefault('home_trade_instability', 0)
        features.setdefault('away_trade_instability', 0)
        features.setdefault('home_ci_widening_factor', 1.0)
        features.setdefault('away_ci_widening_factor', 1.0)

    # ── September discount ────────────────────────────────────────────────────
    sept_ci = 1.0
    if features.get('is_september'):
        sept_ci = 1.0 / SEPTEMBER_RELIABILITY_DISCOUNT  # ~1.18

    # ── Composite CI widening ─────────────────────────────────────────────────
    ci_widening = compute_ci_widening_factor(
        home_trade_ci, away_trade_ci,
        home_callup_ci, away_callup_ci,
        home_opener_ci, away_opener_ci,
        sept_ci,
    )
    features['ci_widening_factor'] = ci_widening

    # ── Data freshness ────────────────────────────────────────────────────────
    try:
        from pipeline.data_freshness import get_freshness, get_data_freshness_report, stale_data_ci_penalty
        freshness_report = get_data_freshness_report(game_row.get('game_date'))
        stale_penalty = stale_data_ci_penalty(freshness_report)
        features['any_critical_data_stale'] = int(freshness_report.get('any_critical_stale', False))
        features['stale_data_ci_penalty']   = stale_penalty
        features['data_as_of'] = {
            'lineups':  str(get_freshness('lineups') or 'unknown'),
            'odds':     str(get_freshness('odds') or 'unknown'),
            'injuries': str(get_freshness('injuries') or 'unknown'),
            'xfip':     str(get_freshness('fangraphs_xfip') or 'unknown'),
            'statcast': str(get_freshness('statcast') or 'unknown'),
        }
        # Also fold stale penalty into overall CI widening
        features['ci_widening_factor'] = compute_ci_widening_factor(
            features['ci_widening_factor'], stale_penalty
        )
    except Exception as e:
        logger.warning(f"data_freshness failed: {e}")
        features.setdefault('any_critical_data_stale', 0)
        features.setdefault('stale_data_ci_penalty', 1.0)
        features.setdefault('data_as_of', {})

    # ── Identifiers ───────────────────────────────────────────────────────────
    features['game_id']   = game_id
    features['home_team'] = home_team
    features['away_team'] = away_team
    features['season']    = season

    return features


def build_features_batch(
    games_df,
    stats_df=None,
    statcast_df=None,
    lineups=None,
    injuries=None,
    umpires_df=None,
    weather_dict=None,
    park_factors_df=None,
    framing_df=None,
    pitch_log_df=None,
    trade_log_df=None,
    schedule_df=None,
    hfa_df=None,
):
    """
    Build features for all games in games_df.
    Returns a pandas DataFrame with one row per game.
    Rows where feature building fails are dropped with a warning.
    """
    rows = []
    for _, game_row in games_df.iterrows():
        try:
            feat = build_game_features(
                game_row, stats_df, statcast_df, lineups, injuries,
                umpires_df, weather_dict, park_factors_df, framing_df,
                pitch_log_df, trade_log_df, schedule_df, hfa_df,
            )
            rows.append(feat)
        except Exception as e:
            logger.error(f"build_game_features failed for {game_row.get('game_id')}: {e}")

    if not rows:
        logger.warning("build_features_batch: no features built")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # Move identifier cols to front
    id_cols = ['game_id', 'home_team', 'away_team', 'season']
    other_cols = [c for c in df.columns if c not in id_cols]
    return df[id_cols + other_cols]
