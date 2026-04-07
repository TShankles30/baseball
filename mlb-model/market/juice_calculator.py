"""
market/juice_calculator.py
Juice / vig calculation and removal utilities.
"""
from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

from market.line_shopping import american_to_decimal, decimal_to_american, implied_prob

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Two-sided juice
# ---------------------------------------------------------------------------

def compute_juice(home_odds: float, away_odds: float) -> float:
    """
    Compute the total juice (vig) on a two-sided market.

    Juice = sum_of_implied_probs - 1.0
    A fair market has juice = 0; a typical book runs 0.04–0.08 (4–8%).

    Parameters
    ----------
    home_odds : float  – American odds for home side
    away_odds : float  – American odds for away side

    Returns
    -------
    float – juice as a decimal (e.g. 0.046 = 4.6 % vig)
    """
    ip_home = implied_prob(home_odds)
    ip_away = implied_prob(away_odds)
    juice = (ip_home + ip_away) - 1.0
    return juice


def no_vig_probability(
    home_odds: float, away_odds: float
) -> Tuple[float, float]:
    """
    Remove vig from a two-sided market using proportional de-vig.

    Parameters
    ----------
    home_odds : float  – American odds for home side
    away_odds : float  – American odds for away side

    Returns
    -------
    (no_vig_home, no_vig_away) – fair probabilities summing to 1.0
    """
    ip_home = implied_prob(home_odds)
    ip_away = implied_prob(away_odds)
    total = ip_home + ip_away
    return ip_home / total, ip_away / total


# ---------------------------------------------------------------------------
# General de-vig for n-sided markets
# ---------------------------------------------------------------------------

def devig(
    odds_list: List[float],
    method: str = "proportional",
) -> List[float]:
    """
    Remove vig from a list of American odds using the specified method.

    Parameters
    ----------
    odds_list : list of float  – American odds for each outcome
    method    : str
        'proportional' – scale raw implied probs so they sum to 1
        'power'        – iterate exponent k so that sum(p_i^(1/k)) = 1
        'additive'     – subtract equal share of juice from each side

    Returns
    -------
    list of float – fair (no-vig) probabilities, same order as odds_list
    """
    if not odds_list:
        raise ValueError("odds_list must not be empty")

    raw_probs = [implied_prob(o) for o in odds_list]
    total = sum(raw_probs)

    if method == "proportional":
        return [p / total for p in raw_probs]

    elif method == "power":
        # Find exponent k such that sum(p_i^(1/k)) = 1
        # Newton's method
        k = 1.0
        for _ in range(200):
            fair = [p ** (1.0 / k) for p in raw_probs]
            s = sum(fair)
            if abs(s - 1.0) < 1e-9:
                break
            # Derivative of sum w.r.t k
            # ds/dk = sum( p_i^(1/k) * (-1/k^2) * ln(p_i) )
            ds = sum(
                (p ** (1.0 / k)) * (-1.0 / k ** 2) * np.log(p)
                for p in raw_probs
            )
            if abs(ds) < 1e-15:
                break
            k -= (s - 1.0) / ds
            k = max(k, 0.01)  # clamp

        fair_probs = [p ** (1.0 / k) for p in raw_probs]
        s = sum(fair_probs)
        return [p / s for p in fair_probs]  # renormalize for numerical safety

    elif method == "additive":
        juice = total - 1.0
        share = juice / len(raw_probs)
        fair = [p - share for p in raw_probs]
        # Clamp negative values
        fair = [max(p, 0.001) for p in fair]
        s = sum(fair)
        return [p / s for p in fair]

    else:
        raise ValueError(
            f"Unknown devig method '{method}'. Choose from: proportional, power, additive"
        )


# ---------------------------------------------------------------------------
# Utility: fair odds from no-vig probs
# ---------------------------------------------------------------------------

def fair_odds_from_probs(probs: List[float]) -> List[float]:
    """
    Convert fair (no-vig) probabilities back to American odds.

    Parameters
    ----------
    probs : list of float  – fair probabilities summing to ~1.0

    Returns
    -------
    list of float – American odds
    """
    result = []
    for p in probs:
        if p <= 0 or p >= 1:
            raise ValueError(f"Probability must be in (0,1), got {p}")
        dec = 1.0 / p
        result.append(decimal_to_american(dec))
    return result


def juice_report(home_odds: float, away_odds: float) -> dict:
    """
    Return a comprehensive juice report for a two-sided market.

    Parameters
    ----------
    home_odds : float  – American odds for home side
    away_odds : float  – American odds for away side

    Returns
    -------
    dict with keys:
        home_odds, away_odds,
        raw_home_prob, raw_away_prob,
        total_juice,
        no_vig_home_prob, no_vig_away_prob,
        fair_home_odds, fair_away_odds,
        power_home_prob, power_away_prob
    """
    raw_home = implied_prob(home_odds)
    raw_away = implied_prob(away_odds)
    juice = compute_juice(home_odds, away_odds)
    nv_home, nv_away = no_vig_probability(home_odds, away_odds)
    fair_home = decimal_to_american(1.0 / nv_home)
    fair_away = decimal_to_american(1.0 / nv_away)

    try:
        pwr = devig([home_odds, away_odds], method="power")
        pwr_home, pwr_away = pwr[0], pwr[1]
    except Exception:
        pwr_home, pwr_away = nv_home, nv_away

    return {
        "home_odds": home_odds,
        "away_odds": away_odds,
        "raw_home_prob": round(raw_home, 4),
        "raw_away_prob": round(raw_away, 4),
        "total_juice": round(juice, 4),
        "no_vig_home_prob": round(nv_home, 4),
        "no_vig_away_prob": round(nv_away, 4),
        "fair_home_odds": round(fair_home, 1),
        "fair_away_odds": round(fair_away, 1),
        "power_home_prob": round(pwr_home, 4),
        "power_away_prob": round(pwr_away, 4),
    }
