"""
Strikeout prop model for full game and first 5 innings.
"""
from __future__ import annotations
import logging
import os, sys

import numpy as np
from scipy.stats import poisson

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import KPROP_MIN_EDGE, KPROP_MIN_IP

logger = logging.getLogger(__name__)


def predict_k_distribution(features_dict: dict) -> dict:
    """
    Predict strikeout distribution using Poisson model.

    Inputs from features_dict:
        home_sp_k_minus_bb : K-BB% for home SP
        away_sp_k_minus_bb : K-BB% for away SP
        ump_k_rate_boost : umpire K-rate modifier
        park_run_factor : park factor (affects K rates slightly)
        innings_scale_factor : game length scale

    Returns
    -------
    dict: {home_lambda, away_lambda, combined_lambda}
    """
    # SP K-BB% → expected Ks per 9 innings
    # League avg K-BB% ~10%, translates to ~8 K/9
    home_k_bb = float(features_dict.get('home_sp_k_minus_bb', 10.0))
    away_k_bb = float(features_dict.get('away_sp_k_minus_bb', 10.0))

    ump_boost = float(features_dict.get('ump_k_rate_boost', 0.0))
    scale = float(features_dict.get('innings_scale_factor', 1.0) or 1.0)

    # ~0.5 Ks per 1% K-BB rate per 9 IP (rough calibration)
    # Base: ~8 K/9 at league average
    home_k9 = max(4.0, 8.0 + home_k_bb * 0.4 + ump_boost * 10.0)
    away_k9 = max(4.0, 8.0 + away_k_bb * 0.4 + ump_boost * 10.0)

    # Scale to actual game innings (SP pitches ~5.5 innings on avg)
    sp_innings = 5.5 * scale
    bp_innings = (9.0 - 5.5) * scale

    # Bullpen Ks at ~0.8x SP rate
    home_lambda = (home_k9 / 9.0) * sp_innings + (home_k9 * 0.8 / 9.0) * bp_innings
    away_lambda = (away_k9 / 9.0) * sp_innings + (away_k9 * 0.8 / 9.0) * bp_innings
    combined_lambda = home_lambda + away_lambda

    return {
        'home_lambda': round(home_lambda, 3),
        'away_lambda': round(away_lambda, 3),
        'combined_lambda': round(combined_lambda, 3),
        'home_k9': round(home_k9, 2),
        'away_k9': round(away_k9, 2),
    }


def predict_ko_prob(features_dict: dict, k_line: float) -> dict:
    """
    Probability of going over/under a strikeout total.

    Parameters
    ----------
    features_dict : game features
    k_line : the strikeout prop line

    Returns
    -------
    dict: {over_prob, under_prob, push_prob, combined_lambda}
    """
    dist = predict_k_distribution(features_dict)
    lam = dist['combined_lambda']

    floor_line = int(k_line)
    if k_line == floor_line:
        # Whole number line — push possible
        push_prob = float(poisson.pmf(floor_line, lam))
        over_prob = float(1.0 - poisson.cdf(floor_line, lam))
        under_prob = float(poisson.cdf(floor_line - 1, lam))
    else:
        push_prob = 0.0
        over_prob = float(1.0 - poisson.cdf(floor_line, lam))
        under_prob = 1.0 - over_prob

    return {
        'over_prob': round(over_prob, 4),
        'under_prob': round(under_prob, 4),
        'push_prob': round(push_prob, 4),
        'combined_lambda': dist['combined_lambda'],
        'k_line': k_line,
    }


def find_k_value_bets(features_dict: dict, k_odds_df) -> list[dict]:
    """
    Find K prop value bets given market odds.

    Parameters
    ----------
    k_odds_df : DataFrame with columns [k_line, over_odds, under_odds, book]

    Returns
    -------
    list of value bet dicts
    """
    from market.juice_calculator import devig

    # Check sample size gate
    home_k_bb = features_dict.get('home_sp_k_minus_bb', 0.0)
    away_k_bb = features_dict.get('away_sp_k_minus_bb', 0.0)

    dist = predict_k_distribution(features_dict)
    value_bets = []

    if k_odds_df is None or k_odds_df.empty if hasattr(k_odds_df, 'empty') else not k_odds_df:
        return []

    import pandas as pd
    if not isinstance(k_odds_df, pd.DataFrame):
        k_odds_df = pd.DataFrame(k_odds_df)

    for _, row in k_odds_df.iterrows():
        k_line     = float(row.get('k_line', 7.5))
        over_odds  = int(row.get('over_odds', -110))
        under_odds = int(row.get('under_odds', -110))
        book       = row.get('book', 'unknown')

        probs = predict_ko_prob(features_dict, k_line)

        # Over edge
        from market.line_shopping import implied_prob as ip_fn
        mkt_over_prob  = ip_fn(over_odds)
        mkt_under_prob = ip_fn(under_odds)
        over_edge  = probs['over_prob']  - mkt_over_prob
        under_edge = probs['under_prob'] - mkt_under_prob

        if abs(over_edge) >= KPROP_MIN_EDGE:
            value_bets.append({
                'bet_type': 'k_over',
                'k_line': k_line,
                'book': book,
                'model_prob': probs['over_prob'],
                'market_prob': mkt_over_prob,
                'edge': round(over_edge, 4),
                'odds': over_odds,
                'combined_lambda': dist['combined_lambda'],
            })
        if abs(under_edge) >= KPROP_MIN_EDGE:
            value_bets.append({
                'bet_type': 'k_under',
                'k_line': k_line,
                'book': book,
                'model_prob': probs['under_prob'],
                'market_prob': mkt_under_prob,
                'edge': round(under_edge, 4),
                'odds': under_odds,
                'combined_lambda': dist['combined_lambda'],
            })

    return sorted(value_bets, key=lambda x: abs(x['edge']), reverse=True)


def k_prop_report(game_id: str, features_dict: dict, k_odds_df=None) -> dict:
    """Full K prop analysis dict for a game."""
    dist = predict_k_distribution(features_dict)
    prob_over_65  = predict_ko_prob(features_dict, 6.5)
    prob_over_75  = predict_ko_prob(features_dict, 7.5)
    prob_over_85  = predict_ko_prob(features_dict, 8.5)

    value_bets = find_k_value_bets(features_dict, k_odds_df) if k_odds_df is not None else []

    return {
        'game_id': game_id,
        'k_distribution': dist,
        'common_lines': {
            '6.5': prob_over_65,
            '7.5': prob_over_75,
            '8.5': prob_over_85,
        },
        'value_bets': value_bets,
        'combined_lambda': dist['combined_lambda'],
    }
