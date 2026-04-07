"""
Home field advantage (HFA) features.

Loads per-team HFA data from a reference CSV or computes it empirically
from a schedule DataFrame. Falls back to league-average defaults when
data is unavailable.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# League-average defaults
# ---------------------------------------------------------------------------

DEFAULT_HFA_RUNS_PER_GAME: float = 0.15
DEFAULT_HFA_WIN_PCT_BOOST: float = 0.025

# Minimum run differential to consider for HFA computation
MIN_RUN_DIFF_CLIP: float = -10.0
MAX_RUN_DIFF_CLIP: float = 10.0


def load_hfa_data(
    hfa_path: str = "data/reference/home_field_advantage.csv",
) -> Optional[pd.DataFrame]:
    """
    Load the home field advantage reference CSV.

    The CSV is expected to have at minimum:
        - team (str): Team abbreviation (e.g. 'LAD')
        - hfa_runs_per_game (float): HFA in runs per game
        - hfa_win_pct_boost (float): HFA as a win-percentage boost

    Args:
        hfa_path: Path to the HFA CSV. Relative paths are resolved from the
            repository root (parent of the ``features/`` directory).

    Returns:
        DataFrame with team-level HFA data, or None if the file cannot be read.
    """
    # Resolve relative path from project root
    if not os.path.isabs(hfa_path):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        hfa_path = os.path.join(repo_root, hfa_path)

    if not os.path.exists(hfa_path):
        logger.warning(
            "load_hfa_data: HFA file not found at '%s', returning None", hfa_path
        )
        return None

    try:
        df = pd.read_csv(hfa_path)
        required = {"team", "hfa_runs_per_game", "hfa_win_pct_boost"}
        missing = required - set(df.columns)
        if missing:
            logger.warning(
                "load_hfa_data: HFA CSV missing columns %s; returning None", missing
            )
            return None
        logger.debug("load_hfa_data: loaded %d team rows from '%s'", len(df), hfa_path)
        return df
    except Exception as exc:
        logger.error("load_hfa_data: failed to read '%s': %s", hfa_path, exc)
        return None


def get_hfa(
    home_team: str,
    hfa_df: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Return HFA estimates for a specific home team.

    If hfa_df is provided and contains a row for home_team, the team-specific
    values are returned. Otherwise the league-average defaults are used.

    Args:
        home_team: Home team abbreviation (e.g. 'LAD').
        hfa_df: Optional DataFrame loaded by load_hfa_data(). If None, defaults
            are returned.

    Returns:
        Dict with keys:
            - home_hfa_runs_per_game (float): Expected HFA run advantage per game.
            - home_hfa_win_pct_boost (float): HFA win-percentage boost (additive).
    """
    runs_per_game = DEFAULT_HFA_RUNS_PER_GAME
    win_pct_boost = DEFAULT_HFA_WIN_PCT_BOOST
    found = False

    if hfa_df is not None and not hfa_df.empty:
        if "team" in hfa_df.columns:
            team_rows = hfa_df[hfa_df["team"].str.upper() == home_team.upper()]
            if not team_rows.empty:
                row = team_rows.iloc[0]
                runs_per_game = float(
                    row.get("hfa_runs_per_game", DEFAULT_HFA_RUNS_PER_GAME)
                    or DEFAULT_HFA_RUNS_PER_GAME
                )
                win_pct_boost = float(
                    row.get("hfa_win_pct_boost", DEFAULT_HFA_WIN_PCT_BOOST)
                    or DEFAULT_HFA_WIN_PCT_BOOST
                )
                found = True

    if not found:
        logger.debug(
            "get_hfa: team '%s' not in hfa_df, using league defaults "
            "(runs=%.3f win_pct=%.4f)",
            home_team, runs_per_game, win_pct_boost,
        )

    # Clamp to sensible ranges
    runs_per_game = float(np.clip(runs_per_game, -1.0, 1.0))
    win_pct_boost = float(np.clip(win_pct_boost, -0.10, 0.10))

    result = {
        "home_hfa_runs_per_game": round(runs_per_game, 4),
        "home_hfa_win_pct_boost": round(win_pct_boost, 4),
    }
    logger.debug(
        "get_hfa: team=%s runs_pg=%.4f win_pct_boost=%.4f found=%s",
        home_team, runs_per_game, win_pct_boost, found,
    )
    return result


def compute_hfa_from_history(
    schedule_df: pd.DataFrame,
    min_games: int = 50,
) -> pd.DataFrame:
    """
    Compute empirical home field advantage for each team from historical results.

    HFA is measured as:
        - runs_per_game: mean(home_runs - away_runs) across all home games
        - win_pct_boost: home_win_pct - 0.500 (deviation from coin-flip)

    Teams with fewer than min_games home games are returned with league-average
    defaults to avoid small-sample noise.

    Args:
        schedule_df: DataFrame of completed games with columns:
            - home_team (str)
            - away_team (str)
            - home_score (int/float): Runs scored by home team
            - away_score (int/float): Runs scored by away team
            - home_win (bool/int): 1 if home team won, 0 otherwise
        min_games: Minimum home games required to compute team-specific HFA.

    Returns:
        DataFrame with columns [team, hfa_runs_per_game, hfa_win_pct_boost, n_games].
        Suitable for use with load_hfa_data() / get_hfa().
    """
    required = {"home_team", "home_score", "away_score", "home_win"}
    missing = required - set(schedule_df.columns)
    if missing:
        raise ValueError(
            f"compute_hfa_from_history: schedule_df missing columns {missing}"
        )

    df = schedule_df.copy()
    df["run_diff"] = (df["home_score"] - df["away_score"]).clip(
        MIN_RUN_DIFF_CLIP, MAX_RUN_DIFF_CLIP
    )
    df["home_win"] = df["home_win"].astype(float)

    records = []
    for team, group in df.groupby("home_team"):
        n = len(group)
        if n < min_games:
            hfa_runs = DEFAULT_HFA_RUNS_PER_GAME
            hfa_win = DEFAULT_HFA_WIN_PCT_BOOST
            logger.debug(
                "compute_hfa_from_history: team=%s only %d games < min_games=%d, "
                "using defaults",
                team, n, min_games,
            )
        else:
            hfa_runs = float(group["run_diff"].mean())
            hfa_win = float(group["home_win"].mean() - 0.500)

        records.append(
            {
                "team": team,
                "hfa_runs_per_game": round(hfa_runs, 4),
                "hfa_win_pct_boost": round(hfa_win, 4),
                "n_games": n,
            }
        )

    result_df = pd.DataFrame(records).sort_values("team").reset_index(drop=True)
    logger.debug(
        "compute_hfa_from_history: computed HFA for %d teams (min_games=%d)",
        len(result_df), min_games,
    )
    return result_df
