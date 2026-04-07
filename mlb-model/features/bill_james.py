"""
Bill James sabermetric estimators: Pythagorean win expectation,
BaseRuns estimator, and run environment adjustments.
"""

from __future__ import annotations

import math
import logging
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pythagorean Win Expectation
# ---------------------------------------------------------------------------

def pythagorean_win_pct(
    runs_scored: float,
    runs_allowed: float,
    exponent: float = 1.83,
) -> float:
    """
    Estimate a team's expected win percentage using the Pythagorean formula.

    Args:
        runs_scored: Total runs scored by the team.
        runs_allowed: Total runs allowed by the team.
        exponent: Pythagorean exponent (default 1.83, Davenport/Smyth refinement).

    Returns:
        Expected win percentage in [0, 1].

    Raises:
        ValueError: If runs_scored or runs_allowed are negative.
    """
    if runs_scored < 0 or runs_allowed < 0:
        raise ValueError(
            f"Runs must be non-negative (scored={runs_scored}, allowed={runs_allowed})"
        )
    if runs_scored == 0 and runs_allowed == 0:
        logger.warning("Both runs_scored and runs_allowed are 0; returning 0.5")
        return 0.5

    rs_exp = runs_scored ** exponent
    ra_exp = runs_allowed ** exponent
    denominator = rs_exp + ra_exp

    if denominator == 0:
        return 0.5

    return rs_exp / denominator


# ---------------------------------------------------------------------------
# BaseRuns Estimator
# ---------------------------------------------------------------------------

def base_runs(
    singles: float,
    doubles: float,
    triples: float,
    hr: float,
    bb: float,
    hbp: float,
    so: float,
    bf: float,
) -> float:
    """
    Estimate runs scored using the BaseRuns (BsR) formula (Smyth).

    Formula components:
        A = on-base events (reach base)
        B = advancement factor
        C = outs
        D = home runs (score automatically)
        BsR = A*B / (B + C) + D

    Args:
        singles: Number of singles (1B).
        doubles: Number of doubles (2B).
        triples: Number of triples (3B).
        hr: Number of home runs.
        bb: Number of walks (BB + IBB).
        hbp: Number of hit by pitches.
        so: Number of strikeouts (used to compute outs).
        bf: Total batters faced.

    Returns:
        Estimated runs scored (float).

    Raises:
        ValueError: If bf <= 0.
    """
    if bf <= 0:
        raise ValueError(f"Batters faced must be positive (bf={bf})")

    hits = singles + doubles + triples + hr

    # A: baserunners (excluding HR, who score automatically)
    A = hits + bb + hbp - hr

    # B: advancement component
    B = (
        1.4 * singles
        + 2.1 * doubles
        + 3.8 * triples
        + 0.9 * hr
        + 0.11 * (bb + hbp)
        - 0.6 * (hits - hr)  # correction for "wasted" runners
    )
    # Clamp B to avoid negative values (edge cases with unusual inputs)
    B = max(B, 0.0)

    # C: outs (bf - hits - bb - hbp)
    C = bf - hits - bb - hbp
    C = max(C, 1.0)  # avoid division by zero

    # D: home runs score automatically
    D = hr

    bsr = A * B / (B + C) + D

    logger.debug(
        "BaseRuns: A=%.2f B=%.2f C=%.2f D=%.2f -> BsR=%.2f",
        A, B, C, D, bsr,
    )
    return max(bsr, 0.0)


# ---------------------------------------------------------------------------
# Run Environment Adjustment
# ---------------------------------------------------------------------------

def adjusted_run_environment(
    park_factor: float,
    ump_factor: float,
) -> float:
    """
    Compute a combined run environment multiplier from park and umpire factors.

    The two factors are multiplicative: a park that inflates runs 5% and an
    umpire who suppresses runs 3% yields a net factor of 0.95 * 1.05 ≈ 1.02.

    Args:
        park_factor: Multiplicative park run factor (1.0 = neutral).
                     Values > 1 indicate a hitter-friendly park.
        ump_factor: Multiplicative umpire run environment factor (1.0 = neutral).
                    Derived from umpire_features.get_ump_features().

    Returns:
        Combined run environment multiplier (float).

    Raises:
        ValueError: If either factor is non-positive.
    """
    if park_factor <= 0:
        raise ValueError(f"park_factor must be positive (got {park_factor})")
    if ump_factor <= 0:
        raise ValueError(f"ump_factor must be positive (got {ump_factor})")

    combined = park_factor * ump_factor

    logger.debug(
        "adjusted_run_environment: park=%.4f ump=%.4f -> combined=%.4f",
        park_factor, ump_factor, combined,
    )
    return combined
