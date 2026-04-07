"""
market/settlement_rules.py
Official MLB bet settlement rules.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_RESULT_WIN = "WIN"
_RESULT_LOSS = "LOSS"
_RESULT_PUSH = "PUSH"


# ── Moneyline ─────────────────────────────────────────────────────────────────

def settle_moneyline(
    home_score: int,
    away_score: int,
    bet_on_home: bool,
) -> str:
    """
    Settle a full-game moneyline bet.

    Parameters
    ----------
    home_score  : int   Final home team score
    away_score  : int   Final away team score
    bet_on_home : bool  True if the bet is on the home team

    Returns
    -------
    'WIN' | 'LOSS' | 'PUSH'
    Baseball moneylines do not push (no ties in MLB), but included for
    completeness (extra-innings always produce a winner).
    """
    if home_score == away_score:
        return _RESULT_PUSH
    home_wins = home_score > away_score
    return _RESULT_WIN if home_wins == bet_on_home else _RESULT_LOSS


# ── Run line ──────────────────────────────────────────────────────────────────

def settle_runline(
    home_score: int,
    away_score: int,
    spread: float,
    bet_on_home: bool,
) -> str:
    """
    Settle a run line bet.

    Standard run line is home -1.5 / away +1.5, but any spread is supported.

    Parameters
    ----------
    home_score  : int   Final home team score
    away_score  : int   Final away team score
    spread      : float Spread from the home team's perspective (e.g. -1.5)
    bet_on_home : bool  True if the bet is on the home side (covering the spread)

    Returns
    -------
    'WIN' | 'LOSS' | 'PUSH'
    """
    # Adjusted margin: home_score + spread vs away_score
    # If betting home -1.5: home wins cover if (home_score - 1.5) > away_score
    # Equivalently: home_score - away_score > 1.5
    home_margin = home_score - away_score
    adjusted_margin = home_margin + spread  # spread is negative for home favourite

    if adjusted_margin > 0:
        covered = True  # home team covered
    elif adjusted_margin < 0:
        covered = False  # away team covered
    else:
        return _RESULT_PUSH

    return _RESULT_WIN if covered == bet_on_home else _RESULT_LOSS


# ── Game total ────────────────────────────────────────────────────────────────

def settle_total(
    home_score: int,
    away_score: int,
    total_line: float,
    bet_over: bool,
) -> str:
    """
    Settle a full-game total (over/under) bet.

    Parameters
    ----------
    home_score  : int   Final home team score
    away_score  : int   Final away team score
    total_line  : float The posted total (e.g. 8.5)
    bet_over    : bool  True if the bet is on the over

    Returns
    -------
    'WIN' | 'LOSS' | 'PUSH'
    """
    actual_total = home_score + away_score
    if actual_total > total_line:
        went_over = True
    elif actual_total < total_line:
        went_over = False
    else:
        return _RESULT_PUSH

    return _RESULT_WIN if went_over == bet_over else _RESULT_LOSS


# ── First five innings ────────────────────────────────────────────────────────

def settle_f5(
    home_f5: int,
    away_f5: int,
    bet_type: str,
    line: float | None = None,
) -> str:
    """
    Settle a first-five-inning (F5) bet.

    Parameters
    ----------
    home_f5   : int   Home team runs scored through 5 innings
    away_f5   : int   Away team runs scored through 5 innings
    bet_type  : str   One of: 'home_ml', 'away_ml', 'over', 'under'
    line      : float Required for 'over'/'under'; the F5 total line

    Returns
    -------
    'WIN' | 'LOSS' | 'PUSH'

    Notes
    -----
    F5 moneyline: tied after 5 innings = PUSH.
    F5 total: same settlement logic as full-game total.
    """
    bet_type = bet_type.lower()

    if bet_type == "home_ml":
        if home_f5 > away_f5:
            return _RESULT_WIN
        elif home_f5 < away_f5:
            return _RESULT_LOSS
        else:
            return _RESULT_PUSH

    elif bet_type == "away_ml":
        if away_f5 > home_f5:
            return _RESULT_WIN
        elif away_f5 < home_f5:
            return _RESULT_LOSS
        else:
            return _RESULT_PUSH

    elif bet_type in ("over", "under"):
        if line is None:
            raise ValueError("'line' must be provided for F5 over/under settlement.")
        bet_over = bet_type == "over"
        return settle_total(home_f5, away_f5, line, bet_over)

    else:
        raise ValueError(
            f"Unknown F5 bet_type '{bet_type}'. "
            "Expected one of: 'home_ml', 'away_ml', 'over', 'under'."
        )


# ── First inning ──────────────────────────────────────────────────────────────

def settle_first_inning(
    h1: int,
    a1: int,
    bet_type: str,
) -> str:
    """
    Settle a first-inning result bet.

    Parameters
    ----------
    h1       : int  Home team runs in the first inning
    a1       : int  Away team runs in the first inning
    bet_type : str  One of: 'home_score', 'away_score', 'over_0.5',
                    'under_0.5', 'home_ml', 'away_ml', 'yrfi', 'nrfi'

    Returns
    -------
    'WIN' | 'LOSS' | 'PUSH'
    """
    bet_type = bet_type.lower().strip()
    combined = h1 + a1

    if bet_type == "home_score":
        # Home team scores in the first inning
        return _RESULT_WIN if h1 > 0 else _RESULT_LOSS

    elif bet_type == "away_score":
        return _RESULT_WIN if a1 > 0 else _RESULT_LOSS

    elif bet_type in ("yrfi", "over_0.5"):
        # Yes runs first inning
        return _RESULT_WIN if combined > 0 else _RESULT_LOSS

    elif bet_type in ("nrfi", "under_0.5"):
        # No runs first inning
        return _RESULT_WIN if combined == 0 else _RESULT_LOSS

    elif bet_type == "home_ml":
        if h1 > a1:
            return _RESULT_WIN
        elif h1 < a1:
            return _RESULT_LOSS
        else:
            return _RESULT_PUSH

    elif bet_type == "away_ml":
        if a1 > h1:
            return _RESULT_WIN
        elif a1 < h1:
            return _RESULT_LOSS
        else:
            return _RESULT_PUSH

    else:
        # Attempt total-line parse: e.g. 'over_1.5', 'under_2.5'
        if bet_type.startswith("over_"):
            try:
                line = float(bet_type.split("_", 1)[1])
                return settle_total(h1, a1, line, bet_over=True)
            except ValueError:
                pass
        elif bet_type.startswith("under_"):
            try:
                line = float(bet_type.split("_", 1)[1])
                return settle_total(h1, a1, line, bet_over=False)
            except ValueError:
                pass

        raise ValueError(
            f"Unknown first-inning bet_type '{bet_type}'. "
            "Supported: 'home_score', 'away_score', 'yrfi', 'nrfi', "
            "'home_ml', 'away_ml', 'over_<line>', 'under_<line>'."
        )


# ── Strikeout prop ────────────────────────────────────────────────────────────

def settle_kprop(
    actual_ks: int,
    k_line: float,
    bet_over: bool,
) -> str:
    """
    Settle a pitcher strikeout prop bet.

    Parameters
    ----------
    actual_ks : int   Actual strikeouts recorded
    k_line    : float The prop line (e.g. 6.5 or 7.0)
    bet_over  : bool  True if the bet is on the over

    Returns
    -------
    'WIN' | 'LOSS' | 'PUSH'
    """
    if actual_ks > k_line:
        went_over = True
    elif actual_ks < k_line:
        went_over = False
    else:
        return _RESULT_PUSH

    return _RESULT_WIN if went_over == bet_over else _RESULT_LOSS


# ── Team total ────────────────────────────────────────────────────────────────

def settle_team_total(
    team_score: int,
    total_line: float,
    bet_over: bool,
) -> str:
    """
    Settle a team total (one side's runs over/under).

    Parameters
    ----------
    team_score : int   Actual runs scored by the team
    total_line : float The posted team total line
    bet_over   : bool  True for over bet

    Returns
    -------
    'WIN' | 'LOSS' | 'PUSH'
    """
    if team_score > total_line:
        went_over = True
    elif team_score < total_line:
        went_over = False
    else:
        return _RESULT_PUSH

    return _RESULT_WIN if went_over == bet_over else _RESULT_LOSS


# ── Rain delay / official game ────────────────────────────────────────────────

def is_official_game(
    innings_played: float,
    home_winning: bool | None = None,
) -> bool:
    """
    Determine whether a rain-delayed game is official per MLB rules.

    MLB rules (effective 2020+):
      - If the home team is ahead after 4.5 innings, the game is official.
      - Otherwise, 5 full innings must be completed.
    The tiebreaker: if tied after 4.5, the game is NOT official until 5 complete.

    Parameters
    ----------
    innings_played : float  Number of innings completed. Use 4.5 to mean
                            the home team has not yet batted in the 5th.
    home_winning   : bool | None
                            True if the home team is currently leading.
                            None = unknown / tied (applies the 5-inning rule).

    Returns
    -------
    bool – True if the game is official (bets will be settled).

    Examples
    --------
    >>> is_official_game(4.5, home_winning=True)   # Home up after top 5
    True
    >>> is_official_game(4.5, home_winning=False)  # Away winning, need 5 full
    False
    >>> is_official_game(5.0)                      # 5 full innings always official
    True
    >>> is_official_game(4.0, home_winning=True)   # Only 4 innings
    False
    """
    # 5 full innings always satisfies the official-game requirement
    if innings_played >= 5.0:
        return True

    # 4.5 innings: home team has had their full at-bat in the 5th only if
    # innings_played is exactly 5.0; 4.5 means top of 5th is complete (away
    # team batted) but home has not yet batted in the bottom of 5th.
    # Per MLB rules: if home team is winning after the away team completes
    # the top of the 5th (they don't need to bat), the game is official.
    if innings_played >= 4.5 and home_winning is True:
        return True

    return False
