"""
Team total predictions (runs scored by one team).
"""
from __future__ import annotations
import logging
import os, sys

import numpy as np
from scipy.stats import poisson

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)


def _team_run_lambda(features_dict: dict, team: str, innings: int = 9) -> float:
    """
    Estimate expected runs for one team using available features.
    """
    prefix = 'home' if team == features_dict.get('home_team') else 'away'
    opp_prefix = 'away' if prefix == 'home' else 'home'

    # Offensive inputs
    wrc_plus   = float(features_dict.get(f'{prefix}_wrc_vs_hand', 100)) / 100
    barrel_adj = 1.0 + (float(features_dict.get(f'{prefix}_barrel_rate', 0.075)) - 0.075) * 3.0
    xwoba      = float(features_dict.get(f'{prefix}_xwOBA', 0.320))

    # Pitching inputs
    opp_xfip   = float(features_dict.get(f'{opp_prefix}_sp_effective_xfip', 4.20))
    opp_bullpen = float(features_dict.get(f'{opp_prefix}_effective_bullpen_xfip', 4.20))

    # Park and environment
    park_rf = float(features_dict.get('park_run_factor', 1.0))
    ump_rf  = float(features_dict.get('ump_run_environment_factor', 1.0))

    # Base lambda: roughly league-average 4.5 runs/9 innings
    # Adjust upward/downward using inputs
    base_lambda = 4.5
    lambda_adj = (
        base_lambda
        * wrc_plus
        * barrel_adj
        * park_rf
        * ump_rf
        * (4.20 / max(opp_xfip, 2.5)) * 0.6   # starter accounts for ~60% of innings
        * (4.20 / max(opp_bullpen, 2.5)) * 0.4  # bullpen accounts for ~40%
    )

    # xwOBA adjustment
    xwoba_factor = 1.0 + (xwoba - 0.320) * 2.0
    lambda_adj *= xwoba_factor

    # Scale for game length
    scale = features_dict.get('innings_scale_factor', 1.0)
    if scale is None:
        scale = 1.0
    lambda_adj *= float(scale)

    # HFA
    if prefix == 'home':
        hfa = float(features_dict.get('home_hfa_runs_per_game', 0.15))
        lambda_adj += hfa * float(scale)

    return max(lambda_adj, 0.5)


def predict_team_total(features_dict: dict, team: str, innings: int = 9) -> dict:
    """
    Predict expected runs for one team.

    Returns
    -------
    dict: {team, expected_runs, poisson_lambda, distribution_5, distribution_10}
    """
    lam = _team_run_lambda(features_dict, team, innings)
    dist = {k: round(float(poisson.pmf(k, lam)), 4) for k in range(11)}

    return {
        'team': team,
        'expected_runs': round(lam, 2),
        'poisson_lambda': round(lam, 4),
        'run_distribution': dist,
    }


def team_total_over_prob(features_dict: dict, team: str, total_line: float, innings: int = 9) -> float:
    """
    Probability team scores OVER total_line runs.

    P(X > line) = 1 - P(X <= floor(line))
    Handles half-lines correctly.
    """
    lam = _team_run_lambda(features_dict, team, innings)
    floor_line = int(total_line)
    prob_under_or_equal = float(poisson.cdf(floor_line, lam))
    prob_over = 1.0 - prob_under_or_equal

    # If whole-number line: split push probability
    if total_line == floor_line:
        push_prob = float(poisson.pmf(floor_line, lam))
        prob_over -= push_prob / 2  # push splits evenly

    return round(max(0.0, min(1.0, prob_over)), 4)


def team_total_report(
    features_dict: dict,
    home_team: str,
    away_team: str,
    home_odds: int | None = None,
    away_odds: int | None = None,
) -> dict:
    """
    Full team total analysis for both teams.
    """
    from market.juice_calculator import devig

    home_pred = predict_team_total(features_dict, home_team)
    away_pred = predict_team_total(features_dict, away_team)

    report = {
        'home_team': home_team,
        'away_team': away_team,
        'home_expected_runs': home_pred['expected_runs'],
        'away_expected_runs': away_pred['expected_runs'],
        'home_run_distribution': home_pred['run_distribution'],
        'away_run_distribution': away_pred['run_distribution'],
    }

    return report
