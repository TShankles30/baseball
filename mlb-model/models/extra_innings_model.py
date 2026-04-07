"""
Extra innings probability model accounting for the runner-on-second rule.

The 2020+ runner-on-second rule fundamentally changes extra-inning dynamics:
    - Teams score in ~57% of extra half-innings (vs ~28% under normal rules).
    - The home team has a structural advantage (bats last).
    - Win probability shifts significantly based on score differential going in.

This module provides:
    - corrected_moneyline_prob(): adjusts moneyline for runner-on-second leverage.
    - predict_extra_innings_prob(): probability game enters extras.
    - ExtraInningsModel: full model class for predicting and explaining extras.
"""

from __future__ import annotations

import logging
import sys
import os
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import poisson as scipy_poisson

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import POST_RULE_CHANGE_SEASONS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants derived from empirical post-2020 data
# ---------------------------------------------------------------------------

# P(team scores) per half-inning with runner on 2nd, no outs
RUNNER_ON_2ND_SCORE_PROB = 0.570          # empirical MLB avg 2020-2024
NORMAL_INNING_SCORE_PROB = 0.280          # historical avg without rule

# Expected runs per half-inning with runner on second, no outs (post-2020 avg)
RUNNER_ON_2ND_EXPECTED_RUNS = 1.12
NORMAL_INNING_EXPECTED_RUNS = 0.50

# Home team wins-last advantage in extra innings (marginal, bats last)
HOME_BATS_LAST_EDGE = 0.03                # +3% to home win prob per extra inning

# Run-differential leverage factors
_SCORE_DIFF_LEVERAGE: dict[int, float] = {
    0: 1.00,   # tied going in — max leverage
    1: 0.72,   # down 1 or up 1
    2: 0.41,   # down 2 or up 2
    3: 0.18,   # down 3 or up 3
}


# ---------------------------------------------------------------------------
# corrected_moneyline_prob
# ---------------------------------------------------------------------------

def corrected_moneyline_prob(
    base_prob_home: float,
    inning: int,
    score_diff: int,
    runner_on_second_rule: bool = True,
    is_post_rule_change: bool = True,
) -> float:
    """
    Adjust home-win moneyline probability for the runner-on-second extra-innings rule.

    Logic:
        1. Determine leverage factor based on current score differential.
        2. Compute the expected scoring probability boost from the rule.
        3. Apply home-bats-last edge per inning of extras.
        4. Blend adjusted probability with base probability by leverage.

    Args:
        base_prob_home: Model's base P(home wins) before extra-inning adjustment.
        inning: Current inning (10+ triggers adjustment, 9 = entering extras).
        score_diff: score_diff = home_runs - away_runs.  Positive means home leads.
        runner_on_second_rule: Whether the rule is active (True for 2020+ seasons).
        is_post_rule_change: Season flag.  If False, rule not active.

    Returns:
        Adjusted P(home wins) clipped to [0.02, 0.98].
    """
    if not runner_on_second_rule or not is_post_rule_change or inning < 9:
        return float(np.clip(base_prob_home, 0.02, 0.98))

    abs_diff = min(abs(score_diff), 3)
    leverage = _SCORE_DIFF_LEVERAGE.get(abs_diff, 0.10)

    # In extras with runner-on-second, scoring is far more common.
    # The team that is trailing benefits most from the rule (more chances).
    # If home trails: away scored in top of extra → home now has runner on 2nd.
    # Boost home's "comeback" probability proportionally.
    scoring_boost_factor = RUNNER_ON_2ND_SCORE_PROB / NORMAL_INNING_SCORE_PROB
    # Each extra inning played: home bats last edge accumulates
    extra_innings_played = max(0, inning - 9)
    home_bats_last_bonus = HOME_BATS_LAST_EDGE * extra_innings_played

    if score_diff < 0:
        # Home is trailing — scoring boost helps them more
        adjusted = base_prob_home * scoring_boost_factor + home_bats_last_bonus
    elif score_diff > 0:
        # Home leads — bats-last bonus is reduced (already advantaged)
        adjusted = base_prob_home + (home_bats_last_bonus * 0.5)
    else:
        # Tied — apply bats-last bonus symmetrically
        adjusted = base_prob_home + home_bats_last_bonus

    # Blend: high-leverage games get full adjustment, low-leverage less
    blended = base_prob_home + leverage * (adjusted - base_prob_home)

    result = float(np.clip(blended, 0.02, 0.98))
    logger.debug(
        "corrected_moneyline_prob: base=%.4f inning=%d diff=%d "
        "leverage=%.2f -> adjusted=%.4f",
        base_prob_home, inning, score_diff, leverage, result,
    )
    return result


# ---------------------------------------------------------------------------
# predict_extra_innings_prob (standalone function)
# ---------------------------------------------------------------------------

def predict_extra_innings_prob(
    game_features: dict,
    lambda_home: Optional[float] = None,
    lambda_away: Optional[float] = None,
) -> float:
    """
    Predict the probability a game goes to extra innings.

    Not a naive 50/50 split — accounts for both teams' expected run rates
    and the scoring environment using the Poisson approximation of a tie.

    Math:
        P(tie after 9) = sum_{k=0}^{inf} P(H=k) * P(A=k)
                       = e^{-(lam_h + lam_a)} * I_0(2 * sqrt(lam_h * lam_a))
        where I_0 is the modified Bessel function of the first kind (order 0).

    Args:
        game_features: Dict of game-level features.  Used to extract lambdas
                       if lambda_home/lambda_away not provided directly.
            Expected keys (all optional, used as fallbacks):
                - 'home_predicted_runs': float
                - 'away_predicted_runs': float
                - 'home_sp_effective_xfip': float
                - 'away_sp_effective_xfip': float
                - 'park_run_factor': float
        lambda_home: Expected home runs over 9 innings (overrides features).
        lambda_away: Expected away runs over 9 innings (overrides features).

    Returns:
        Probability in [0, 1] that the game goes to extra innings.
    """
    from scipy.special import iv as scipy_bessel_iv

    # ── Resolve lambdas ───────────────────────────────────────────────
    if lambda_home is None:
        lambda_home = _extract_lambda(game_features, side="home")
    if lambda_away is None:
        lambda_away = _extract_lambda(game_features, side="away")

    lambda_home = max(lambda_home, 0.01)
    lambda_away = max(lambda_away, 0.01)

    # ── Poisson tie probability ───────────────────────────────────────
    # P(X=Y) = e^{-(lh+la)} * I_0(2*sqrt(lh*la))
    bessel_arg = 2.0 * np.sqrt(lambda_home * lambda_away)
    p_tie = np.exp(-(lambda_home + lambda_away)) * scipy_bessel_iv(0, bessel_arg)
    p_tie = float(np.clip(p_tie, 0.0, 1.0))

    logger.debug(
        "predict_extra_innings_prob: lam_home=%.3f lam_away=%.3f p_tie=%.4f",
        lambda_home, lambda_away, p_tie,
    )
    return p_tie


def _extract_lambda(features: dict, side: str) -> float:
    """
    Extract or estimate expected runs for a given side from feature dict.
    """
    run_key = f"{side}_predicted_runs"
    if run_key in features:
        return float(features[run_key])

    # Fallback: crude xFIP-to-runs conversion (~ERA proxy)
    xfip_key = f"{side}_sp_effective_xfip"
    opp_key = "away_sp_effective_xfip" if side == "home" else "home_sp_effective_xfip"
    park_factor = float(features.get("park_run_factor", 1.0))

    xfip = float(features.get(xfip_key, 4.20))
    opp_xfip = float(features.get(opp_key, 4.20))

    # Rough run estimator: (sp_xfip * 0.55 + opp_xfip * 0.45) * park_factor / 9 * 9
    estimated_runs = ((xfip * 0.45 + opp_xfip * 0.55) / 2.0) * park_factor
    return max(estimated_runs, 0.5)


# ---------------------------------------------------------------------------
# ExtraInningsModel class
# ---------------------------------------------------------------------------

class ExtraInningsModel:
    """
    Full model for extra-innings analysis.

    Provides:
        - predict_extra_innings_prob(): probability game goes extras.
        - corrected_moneyline_prob(): moneyline adjustment for runner rule.
        - simulate_extra_inning(): Monte Carlo half-inning simulation.
    """

    def __init__(self, runner_on_second_rule: bool = True) -> None:
        self.runner_on_second_rule = runner_on_second_rule

    def predict_extra_innings_prob(
        self,
        game_features: dict,
        lambda_home: Optional[float] = None,
        lambda_away: Optional[float] = None,
    ) -> float:
        """
        Wrapper around module-level predict_extra_innings_prob.
        """
        return predict_extra_innings_prob(
            game_features,
            lambda_home=lambda_home,
            lambda_away=lambda_away,
        )

    def corrected_moneyline_prob(
        self,
        base_prob_home: float,
        inning: int,
        score_diff: int,
        is_post_rule_change: bool = True,
    ) -> float:
        """
        Wrapper around module-level corrected_moneyline_prob.
        """
        return corrected_moneyline_prob(
            base_prob_home=base_prob_home,
            inning=inning,
            score_diff=score_diff,
            runner_on_second_rule=self.runner_on_second_rule,
            is_post_rule_change=is_post_rule_change,
        )

    def simulate_extra_inning(
        self,
        lambda_batting_team: float,
        lambda_fielding_team: float,
        n_simulations: int = 10_000,
        rng: Optional[np.random.Generator] = None,
    ) -> dict:
        """
        Monte Carlo simulate a single extra inning (both half-innings).

        With runner on second, no outs, expected runs follow an adjusted
        Poisson distribution shifted by the runner's expected contribution.

        Args:
            lambda_batting_team: Full-game lambda for the batting team.
            lambda_fielding_team: Full-game lambda for the fielding team.
            n_simulations: Number of Monte Carlo trials.
            rng: Optional numpy random Generator for reproducibility.

        Returns:
            Dict with keys:
                - 'p_batting_wins': P(batting team wins the inning)
                - 'p_fielding_wins': P(fielding team wins the inning)
                - 'p_still_tied': P(tied after inning)
                - 'expected_runs_batting': E[runs] for batting team
                - 'expected_runs_fielding': E[runs] for fielding team
        """
        if rng is None:
            rng = np.random.default_rng(seed=42)

        # Per-half-inning lambda (9 innings) boosted by runner-on-2nd
        lam_b = (lambda_batting_team / 9.0) * (
            RUNNER_ON_2ND_EXPECTED_RUNS / NORMAL_INNING_EXPECTED_RUNS
            if self.runner_on_second_rule else 1.0
        )
        lam_f = (lambda_fielding_team / 9.0) * (
            RUNNER_ON_2ND_EXPECTED_RUNS / NORMAL_INNING_EXPECTED_RUNS
            if self.runner_on_second_rule else 1.0
        )

        # Simulate top half (fielding team bats first in extras context)
        # Actually: away bats top, home bats bottom.  batting_team = away here.
        top_runs = rng.poisson(lam_b, size=n_simulations)
        bot_runs = rng.poisson(lam_f, size=n_simulations)

        batting_wins = (bot_runs > top_runs).sum()
        fielding_wins = (top_runs > bot_runs).sum()
        still_tied = (top_runs == bot_runs).sum()

        return {
            "p_batting_wins": float(batting_wins / n_simulations),
            "p_fielding_wins": float(fielding_wins / n_simulations),
            "p_still_tied": float(still_tied / n_simulations),
            "expected_runs_batting": float(np.mean(top_runs)),
            "expected_runs_fielding": float(np.mean(bot_runs)),
        }

    def explain(
        self,
        game_features: dict,
        lambda_home: Optional[float] = None,
        lambda_away: Optional[float] = None,
        base_prob_home: float = 0.50,
        inning: int = 9,
        score_diff: int = 0,
    ) -> dict:
        """
        Full explanation dict for extra-innings analysis.

        Returns:
            Dict with p_extras, corrected_home_win_prob, runner_rule_active,
            and raw inputs.
        """
        p_extras = self.predict_extra_innings_prob(
            game_features, lambda_home=lambda_home, lambda_away=lambda_away
        )
        corrected = self.corrected_moneyline_prob(
            base_prob_home=base_prob_home,
            inning=inning,
            score_diff=score_diff,
        )
        return {
            "p_extras": p_extras,
            "corrected_home_win_prob": corrected,
            "base_home_win_prob": base_prob_home,
            "runner_rule_active": self.runner_on_second_rule,
            "inning": inning,
            "score_diff": score_diff,
            "lambda_home": lambda_home,
            "lambda_away": lambda_away,
        }
