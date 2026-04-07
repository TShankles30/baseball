"""
Doubleheader-specific feature engineering.

Modern MLB doubleheaders (since 2020) use 7-inning games for both games.
This module detects doubleheader situations, scales Poisson run expectations
for shortened games, and flags bullpen depletion in game 2.
"""

from __future__ import annotations

import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DH_INNINGS

logger = logging.getLogger(__name__)

# Standard full-game innings
STANDARD_INNINGS = 9

# Scale factor for a 7-inning game vs 9 innings
SEVEN_INNING_SCALE: float = DH_INNINGS / STANDARD_INNINGS  # ≈ 0.778


def compute_dh_features(game_row: pd.Series | dict) -> dict:
    """
    Compute doubleheader-specific features from a game schedule row.

    In a doubleheader:
    - Both games are DH_INNINGS (7) innings since 2020.
    - Game 2 typically faces bullpen depletion from Game 1.
    - Run expectations and totals must be scaled accordingly.

    Args:
        game_row: A row from the games DataFrame (pd.Series or dict) with at
            minimum:
                - is_doubleheader (bool/int): 1 if this is a DH game.
                - game_number (int): 1 or 2 within the doubleheader.
            Optional:
                - game1_bullpen_pitches (int): Pitches thrown by bullpen in
                  game 1 (used to confirm depletion for game 2).

    Returns:
        Dict with keys:
            - is_doubleheader (bool): True if this game is part of a DH.
            - game_number (int): 1 or 2 (1 if not a DH).
            - is_seven_inning_game (bool): True when DH game 2 (or any DH game
              per current rules).
            - innings_scale_factor (float): 7/9 ≈ 0.778 for 7-inning game,
              else 1.0.
            - game2_bullpen_depletion (bool): True if this is DH game 2
              (bullpen stress from game 1 assumed).
    """
    # Support both dict and pd.Series input
    if isinstance(game_row, pd.Series):
        row = game_row.to_dict()
    else:
        row = dict(game_row)

    # Parse is_doubleheader
    raw_dh = row.get("is_doubleheader", False)
    is_doubleheader: bool = bool(raw_dh) and raw_dh not in (0, "0", "False", "false", "N", "n")

    # Parse game_number (defaults to 1 if not a DH)
    raw_game_num = row.get("game_number", 1)
    try:
        game_number = int(raw_game_num)
    except (TypeError, ValueError):
        game_number = 1

    if not is_doubleheader:
        game_number = 1

    # Under current MLB rules both DH games are DH_INNINGS (7) innings
    is_seven_inning_game: bool = is_doubleheader

    innings_scale_factor: float = SEVEN_INNING_SCALE if is_seven_inning_game else 1.0

    # Bullpen depletion: game 2 of a doubleheader always faces depletion risk
    # regardless of game 1 pitch count (conservative assumption)
    game2_bullpen_depletion: bool = is_doubleheader and game_number == 2

    result = {
        "is_doubleheader": is_doubleheader,
        "game_number": game_number,
        "is_seven_inning_game": is_seven_inning_game,
        "innings_scale_factor": round(innings_scale_factor, 6),
        "game2_bullpen_depletion": game2_bullpen_depletion,
    }

    logger.debug(
        "compute_dh_features: dh=%s game_num=%d seven_inn=%s scale=%.4f depletion=%s",
        is_doubleheader, game_number, is_seven_inning_game,
        innings_scale_factor, game2_bullpen_depletion,
    )
    return result


def adjust_poisson_lambda_for_innings(
    base_lambda_9: float,
    innings: int | float,
) -> float:
    """
    Scale a 9-inning Poisson run-scoring lambda for a shorter (or longer) game.

    The base_lambda_9 represents the expected number of runs in a standard
    9-inning game. For a 7-inning game the expectation is simply scaled
    proportionally (innings / 9).

    Args:
        base_lambda_9: Expected runs in a 9-inning game (Poisson lambda).
        innings: Number of innings in the actual game (e.g. 7 for DH games).

    Returns:
        Adjusted Poisson lambda for the specified game length.

    Raises:
        ValueError: If base_lambda_9 < 0 or innings <= 0.
    """
    if base_lambda_9 < 0:
        raise ValueError(
            f"adjust_poisson_lambda_for_innings: base_lambda_9 must be >= 0 "
            f"(got {base_lambda_9})"
        )
    if innings <= 0:
        raise ValueError(
            f"adjust_poisson_lambda_for_innings: innings must be > 0 "
            f"(got {innings})"
        )

    scale = float(innings) / float(STANDARD_INNINGS)
    adjusted = base_lambda_9 * scale

    logger.debug(
        "adjust_poisson_lambda_for_innings: base=%.4f innings=%s scale=%.4f -> %.4f",
        base_lambda_9, innings, scale, adjusted,
    )
    return round(adjusted, 6)
