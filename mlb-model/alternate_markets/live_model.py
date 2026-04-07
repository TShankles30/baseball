"""
Live betting model (in-game win probability updates).
Uses simplified state-based approach with pre-computed win expectancy tables.
"""
from __future__ import annotations
import logging
import numpy as np

logger = logging.getLogger(__name__)

# Pre-computed win expectancy by (inning, half, score_diff) approximation
# Based on historical MLB win expectancy tables (simplified)
# score_diff = home_score - away_score
# positive = home leading, negative = home trailing

def _base_win_prob_from_state(inning: int, top_or_bot: str, score_diff: int) -> float:
    """
    Approximate home team win probability given game state.
    Uses a logistic function fitted to historical MLB win expectancy tables.
    """
    # Innings of game remaining (half-inning precision)
    innings_played = (inning - 1) + (0.5 if top_or_bot == 'bot' else 0.0)
    innings_remaining = max(0, 9.0 - innings_played)

    # Logit adjustment based on score differential
    # Each run is worth roughly 0.12 logit units early, more late
    if innings_remaining < 0.01:
        # Game over
        if score_diff > 0:
            return 1.0
        if score_diff < 0:
            return 0.0
        return 0.5

    run_value_per_inning = 0.12 * (1.0 + (9.0 - innings_remaining) / 18.0)
    logit = score_diff * run_value_per_inning / max(innings_remaining ** 0.4, 0.5)
    return 1.0 / (1.0 + np.exp(-logit))


def update_win_probability(
    inning: int,
    top_or_bot: str,
    score_diff: int,
    outs: int,
    runners_on_base: list[int],
    home_bullpen_quality: float = 4.20,
    away_bullpen_quality: float = 4.20,
) -> float:
    """
    Update home win probability given current in-game state.

    Parameters
    ----------
    inning : int (1-9+)
    top_or_bot : 'top' or 'bot'
    score_diff : home_score - away_score
    outs : 0, 1, or 2
    runners_on_base : list of base positions occupied, e.g. [1, 3] for 1st and 3rd
    home_bullpen_quality : xFIP of home bullpen (lower = better)
    away_bullpen_quality : xFIP of away bullpen

    Returns
    -------
    float — home win probability [0, 1]
    """
    base_prob = _base_win_prob_from_state(inning, top_or_bot, score_diff)

    # Adjust for bullpen quality advantage
    if inning >= 7:
        # Bullpen becomes more important in late innings
        bullpen_diff = away_bullpen_quality - home_bullpen_quality  # positive = home advantage
        bullpen_adj = bullpen_diff * 0.01  # small adjustment
        base_prob = max(0.0, min(1.0, base_prob + bullpen_adj))

    # Adjust for run expectancy from baserunners (rough heuristic)
    runners = len(runners_on_base)
    if runners > 0 and outs < 2:
        # Batting team has upside from runners
        run_expectancy_bonus = runners * 0.01 * max(0, 2 - outs)
        if top_or_bot == 'top':
            # Away batting — runners hurt home prob
            base_prob = max(0.0, base_prob - run_expectancy_bonus)
        else:
            # Home batting — runners help home prob
            base_prob = min(1.0, base_prob + run_expectancy_bonus)

    return round(float(base_prob), 4)


def live_total_probability(
    runs_scored_so_far: int,
    inning: int,
    outs: int,
    current_total_line: float,
    expected_runs_remaining: float | None = None,
) -> dict:
    """
    Compute over/under probability for the total in a live game.

    Parameters
    ----------
    runs_scored_so_far : total runs in game so far
    inning : current inning
    outs : current outs (0, 1, 2)
    current_total_line : the current live total line
    expected_runs_remaining : override estimate (uses heuristic if None)

    Returns
    -------
    dict: {expected_final_total, over_prob, under_prob}
    """
    from scipy.stats import poisson

    # Estimate remaining runs
    innings_played = (inning - 1) + outs / 3.0
    innings_remaining = max(0, 9.0 - innings_played)

    if expected_runs_remaining is None:
        # League average ~9 runs/game → ~1 run per inning total
        expected_runs_remaining = innings_remaining * 1.0

    expected_final = runs_scored_so_far + expected_runs_remaining

    # Probability that remaining runs exceed (line - runs_so_far)
    runs_needed = current_total_line - runs_scored_so_far

    if runs_needed <= 0:
        # Already over
        return {
            'expected_final_total': round(expected_final, 2),
            'over_prob': 1.0,
            'under_prob': 0.0,
        }

    lam = expected_runs_remaining
    over_prob = float(1.0 - poisson.cdf(int(runs_needed) - 1, lam))
    under_prob = 1.0 - over_prob

    # Handle half-line (no push possible)
    if runs_needed != int(runs_needed):
        pass  # Poisson is discrete, no push

    return {
        'expected_final_total': round(expected_final, 2),
        'over_prob': round(over_prob, 4),
        'under_prob': round(under_prob, 4),
        'lam_remaining': round(lam, 2),
    }
