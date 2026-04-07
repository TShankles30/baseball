"""
models/closing_line_model.py
Predicts where a betting line will close given current movement data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TIMING_BUCKETS_HOURS

# ── Remaining movement fractions by hours-to-game ────────────────────────────
# Empirical estimates: what fraction of total movement is still expected to occur
# given N hours remaining until game time.
_HOURS_ANCHORS = [48.0, 24.0, 12.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.0]
_REMAINING_FRACTION = [0.80, 0.60, 0.45, 0.35, 0.25, 0.10, 0.05, 0.02, 0.0]

# Steam multiplier: when steam is detected, remaining movement is amplified.
_STEAM_MULTIPLIER = 1.50

# Per-book tendency to move lines (relative to baseline of 1.0)
_BOOK_MOVEMENT_FACTORS: dict[str, float] = {
    "pinnacle": 1.20,
    "circa": 1.15,
    "westgate": 1.10,
    "betonline": 1.00,
    "bookmaker": 1.00,
    "draftkings": 0.90,
    "fanduel": 0.88,
    "betmgm": 0.85,
    "caesars": 0.85,
    "bovada": 0.80,
}
_DEFAULT_BOOK_FACTOR = 1.00

# CI half-width is proportional to remaining fraction
_CI_SCALE = 25.0  # cents at 100% remaining fraction


# ── Public helpers ────────────────────────────────────────────────────────────

def line_move_direction(opening: float, current: float) -> str:
    """
    Classify direction of line movement.

    Positive American odds: higher number = longer odds for that side.
    Convention: movement 'toward_home' means current line is more favourable
    for the away side (home odds drifted out / price shortened for away).
    We use a 2-cent dead-band to define 'stable'.

    Parameters
    ----------
    opening : float  American odds at open (home side)
    current : float  Current American odds (home side)

    Returns
    -------
    'toward_home' | 'toward_away' | 'stable'
    """
    move = _american_cents_move(opening, current)
    if abs(move) < 2.0:
        return "stable"
    # If home price shortened (fewer cents required to win 100), money came in
    # on home → line moved toward home.
    if move < 0:
        return "toward_home"
    return "toward_away"


def expected_move_magnitude(
    hours_to_game: float,
    book: str = "pinnacle",
    current_steam_detected: bool = False,
) -> float:
    """
    Expected remaining line movement in cents (American odds cents).

    Parameters
    ----------
    hours_to_game         : float  Hours until first pitch
    book                  : str    Book name (drives sensitivity factor)
    current_steam_detected: bool   Whether steam move is active right now

    Returns
    -------
    float – expected remaining movement in cents (always >= 0)
    """
    remaining_fraction = _interpolate_remaining_fraction(hours_to_game)
    book_factor = _BOOK_MOVEMENT_FACTORS.get(book.lower(), _DEFAULT_BOOK_FACTOR)
    steam_factor = _STEAM_MULTIPLIER if current_steam_detected else 1.0

    magnitude = _CI_SCALE * remaining_fraction * book_factor * steam_factor
    return max(magnitude, 0.0)


def predict_closing_line(
    opening_line: float,
    current_line: float,
    features_dict: dict,
    hours_to_game: float,
) -> dict:
    """
    Predict the closing American odds line using a simple linear regression
    approach trained on line movement dynamics.

    The model assumes:
      predicted_close = current_line + expected_additional_move

    where expected_additional_move is estimated from the velocity of existing
    movement (opening → current) scaled by the remaining movement fraction.

    Parameters
    ----------
    opening_line  : float  Opening American odds (home side)
    current_line  : float  Current American odds (home side)
    features_dict : dict   Feature dict; used keys:
                             'book'                 (str, default 'pinnacle')
                             'steam_detected'       (bool, default False)
                             'public_pct_home'      (float 0-1, optional)
    hours_to_game : float  Hours until first pitch

    Returns
    -------
    dict with keys:
        predicted_closing_odds (float, American)
        confidence_interval    (tuple[float, float])
        remaining_fraction     (float)
        expected_move_cents    (float)
        direction              (str)
    """
    book = features_dict.get("book", "pinnacle")
    steam = bool(features_dict.get("steam_detected", False))
    public_pct_home = features_dict.get("public_pct_home", None)

    # Already-observed move (cents)
    observed_move = _american_cents_move(opening_line, current_line)

    # Fraction of movement already done
    remaining_fraction = _interpolate_remaining_fraction(hours_to_game)
    completed_fraction = 1.0 - remaining_fraction

    # Velocity-based estimate of total movement
    if completed_fraction > 0.05:
        total_move_estimate = observed_move / completed_fraction
    else:
        # Too early: use a conservative near-zero estimate
        total_move_estimate = observed_move

    # Public-betting adjustment: if >65% public on home, fade slightly
    if public_pct_home is not None:
        fade_factor = (public_pct_home - 0.50) * 0.10
        total_move_estimate += fade_factor * _CI_SCALE

    # Predicted additional move
    additional_move = total_move_estimate * remaining_fraction

    # Book sensitivity
    book_factor = _BOOK_MOVEMENT_FACTORS.get(book.lower(), _DEFAULT_BOOK_FACTOR)
    steam_factor = _STEAM_MULTIPLIER if steam else 1.0
    additional_move *= book_factor * steam_factor

    predicted_closing_cents = _to_cents(current_line) + additional_move
    predicted_closing_odds = _from_cents(predicted_closing_cents)

    # Confidence interval: wider when more time remains
    ci_half = _CI_SCALE * remaining_fraction * book_factor * steam_factor
    ci_lower = _from_cents(predicted_closing_cents - ci_half)
    ci_upper = _from_cents(predicted_closing_cents + ci_half)

    return {
        "predicted_closing_odds": round(predicted_closing_odds, 1),
        "confidence_interval": (round(ci_lower, 1), round(ci_upper, 1)),
        "remaining_fraction": round(remaining_fraction, 4),
        "expected_move_cents": round(ci_half, 2),
        "direction": line_move_direction(opening_line, current_line),
    }


# ── Private helpers ───────────────────────────────────────────────────────────

def _interpolate_remaining_fraction(hours_to_game: float) -> float:
    """Linear interpolation of remaining movement fraction."""
    hours = max(hours_to_game, 0.0)
    if hours >= _HOURS_ANCHORS[0]:
        return _REMAINING_FRACTION[0]
    if hours <= _HOURS_ANCHORS[-1]:
        return _REMAINING_FRACTION[-1]
    for i in range(len(_HOURS_ANCHORS) - 1):
        h_high = _HOURS_ANCHORS[i]
        h_low = _HOURS_ANCHORS[i + 1]
        if h_low <= hours <= h_high:
            t = (hours - h_low) / (h_high - h_low)
            return _REMAINING_FRACTION[i + 1] + t * (
                _REMAINING_FRACTION[i] - _REMAINING_FRACTION[i + 1]
            )
    return _REMAINING_FRACTION[-1]


def _to_cents(american_odds: float) -> float:
    """
    Convert American odds to a continuous 'cents' scale for arithmetic.
    Negative odds: return the raw value (e.g. -110 → -110).
    Positive odds: return the raw value (e.g. +130 → +130).
    We operate in the raw American scale; 'cents' = 1 unit of American odds.
    """
    return float(american_odds)


def _from_cents(cents: float) -> float:
    """Inverse of _to_cents – clamp to valid American odds ranges."""
    if -99 < cents < 100:
        # Snap to nearest valid value
        if cents >= 0:
            cents = 100.0
        else:
            cents = -100.0
    return float(cents)


def _american_cents_move(opening: float, current: float) -> float:
    """
    Signed cents move from opening to current.
    Positive = line drifted (longer odds / away money came in on home).
    Negative = line shortened (home favoured more).
    """
    return _to_cents(current) - _to_cents(opening)
