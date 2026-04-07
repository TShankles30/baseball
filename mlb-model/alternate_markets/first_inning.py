import numpy as np
from scipy.stats import poisson
from typing import Dict, Any


# Baseline first-inning expected runs for an average MLB game
_BASELINE_FIRST_INNING_RUNS = 0.50  # average runs scored in the 1st inning per team


def _sp_xfip_to_lambda(sp_xfip: float) -> float:
    """
    Convert a starting pitcher's xFIP to expected first-inning runs allowed per team.
    League average xFIP ~4.00 corresponds to baseline 0.50 runs per inning.
    Each 1.0 xFIP above average adds ~0.08 expected runs.
    """
    league_avg_xfip = 4.00
    delta = sp_xfip - league_avg_xfip
    return max(0.05, _BASELINE_FIRST_INNING_RUNS + delta * 0.08)


def _lineup_quality_factor(wrc_plus: float) -> float:
    """
    Lineup quality adjustment based on wRC+.
    100 = league average (factor = 1.0).
    Each 10 wRC+ above/below average adds/subtracts 5% to lambda.
    """
    return max(0.50, 1.0 + (wrc_plus - 100) / 200.0)


def _ump_runs_factor(ump_k_rate_boost: float, ump_bb_rate_boost: float) -> float:
    """
    Umpire tendencies: high K ump -> fewer baserunners -> fewer runs.
    ump_k_rate_boost: positive = ump calls more Ks than average.
    ump_bb_rate_boost: positive = ump calls more BBs than average.
    """
    # More Ks = fewer baserunners = fewer runs
    # More BBs = more baserunners = more runs
    k_adj = -ump_k_rate_boost * 0.05
    bb_adj = ump_bb_rate_boost * 0.04
    factor = 1.0 + k_adj + bb_adj
    return max(0.50, min(factor, 2.0))


def predict_first_inning(features_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict first-inning scoring probabilities using Poisson model.

    Expected features_dict keys:
      - home_sp_xfip : float (home starter's xFIP, e.g. 3.85)
      - away_sp_xfip : float (away starter's xFIP)
      - home_sp_stuff_grade : float (optional, 1-10 scale, default 5.0)
      - away_sp_stuff_grade : float (optional)
      - home_lineup_wrc_plus : float (home lineup wRC+, default 100)
      - away_lineup_wrc_plus : float
      - ump_k_rate_boost : float (ump K tendency vs average, default 0.0)
      - ump_bb_rate_boost : float (ump BB tendency vs average, default 0.0)
      - park_run_factor : float (park run factor, 1.0 = neutral, default 1.0)

    Returns dict:
      - home_score_prob: P(home scores in 1st)
      - away_score_prob: P(away scores in 1st)
      - scoreless_inning_prob: P(neither team scores in 1st)
      - home_lambda: expected home runs in 1st
      - away_lambda: expected away runs in 1st
      - expected_runs: total expected runs in 1st inning
      - over_prob_0_5: P(total runs > 0.5, i.e. at least 1 run scored)
    """
    home_sp_xfip = float(features_dict.get('home_sp_xfip', 4.00))
    away_sp_xfip = float(features_dict.get('away_sp_xfip', 4.00))
    home_stuff = float(features_dict.get('home_sp_stuff_grade', 5.0))
    away_stuff = float(features_dict.get('away_sp_stuff_grade', 5.0))
    home_wrc = float(features_dict.get('home_lineup_wrc_plus', 100.0))
    away_wrc = float(features_dict.get('away_lineup_wrc_plus', 100.0))
    ump_k_boost = float(features_dict.get('ump_k_rate_boost', 0.0))
    ump_bb_boost = float(features_dict.get('ump_bb_rate_boost', 0.0))
    park_factor = float(features_dict.get('park_run_factor', 1.0))

    # Stuff grade adjustment: 7+ stuff = reduce lambda, <4 = increase lambda
    # Centered at 5 (average), each point difference adjusts by ~2%
    home_stuff_adj = 1.0 - (home_stuff - 5.0) * 0.02
    away_stuff_adj = 1.0 - (away_stuff - 5.0) * 0.02

    # Away team faces home starter; home team faces away starter
    # Lambda for away runs = fn(home_sp) * away lineup quality * ump * park
    away_base_lambda = _sp_xfip_to_lambda(home_sp_xfip) * home_stuff_adj
    away_lambda = (
        away_base_lambda
        * _lineup_quality_factor(away_wrc)
        * _ump_runs_factor(ump_k_boost, ump_bb_boost)
        * park_factor
    )

    home_base_lambda = _sp_xfip_to_lambda(away_sp_xfip) * away_stuff_adj
    home_lambda = (
        home_base_lambda
        * _lineup_quality_factor(home_wrc)
        * _ump_runs_factor(ump_k_boost, ump_bb_boost)
        * park_factor
    )

    # Clamp to reasonable range
    home_lambda = max(0.05, min(home_lambda, 3.0))
    away_lambda = max(0.05, min(away_lambda, 3.0))

    # P(team scores) = 1 - P(0 runs) = 1 - Poisson(lambda, k=0)
    home_score_prob = 1.0 - float(poisson.pmf(0, home_lambda))
    away_score_prob = 1.0 - float(poisson.pmf(0, away_lambda))

    # P(scoreless inning) = P(home=0) * P(away=0) assuming independence
    scoreless_inning_prob = float(poisson.pmf(0, home_lambda)) * float(poisson.pmf(0, away_lambda))

    # Total runs in 1st inning
    total_lambda = home_lambda + away_lambda
    # P(over 0.5) = P(at least 1 total run) = 1 - P(0 total runs)
    # Since home and away are approximately independent:
    over_prob_0_5 = 1.0 - scoreless_inning_prob

    return {
        'home_score_prob': round(home_score_prob, 4),
        'away_score_prob': round(away_score_prob, 4),
        'scoreless_inning_prob': round(scoreless_inning_prob, 4),
        'home_lambda': round(home_lambda, 4),
        'away_lambda': round(away_lambda, 4),
        'expected_runs': round(total_lambda, 4),
        'over_prob_0_5': round(over_prob_0_5, 4),
        'under_prob_0_5': round(1.0 - over_prob_0_5, 4),
    }
