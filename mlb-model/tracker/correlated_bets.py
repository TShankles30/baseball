import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing import List, Dict, Optional, Any

from config import CORRELATION_MATRIX


def get_correlation(
    bet_type_1: str,
    bet_type_2: str,
    same_game: bool = False,
) -> float:
    """
    Look up correlation between two bet types.
    Returns value from CORRELATION_MATRIX, or 0.0 if not found.
    If same_game=False and bet types are from different games, reduce correlation.
    """
    key = (bet_type_1, bet_type_2)
    rev_key = (bet_type_2, bet_type_1)

    corr = CORRELATION_MATRIX.get(key, CORRELATION_MATRIX.get(rev_key, 0.0))

    # Cross-game correlations are reduced (shared pitcher, weather, etc. not modeled here)
    if not same_game:
        # Apply a decay factor — different games are largely independent
        corr = corr * 0.10 if abs(corr) < 1.0 else corr

    return corr


def compute_correlated_exposure(open_bets: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute total correlated exposure across all open bets.
    Groups bets by game_id to find same-game correlated exposures.

    Returns dict:
      - total_units: sum of all open bet units
      - correlated_units: weighted units adjusting for correlation
      - by_game: dict of game_id -> list of bets with correlation info
      - max_single_game_exposure: highest units at risk in one game
      - correlation_pairs: list of (bet1, bet2, corr, game_id)
    """
    if not open_bets:
        return {
            'total_units': 0.0,
            'correlated_units': 0.0,
            'by_game': {},
            'max_single_game_exposure': 0.0,
            'correlation_pairs': [],
        }

    # Group by game
    by_game: Dict[str, list] = {}
    for bet in open_bets:
        gid = bet.get('game_id', 'unknown')
        by_game.setdefault(gid, []).append(bet)

    total_units = sum(b.get('units', 0) for b in open_bets if b.get('units') is not None)
    correlated_exposure = 0.0
    correlation_pairs = []
    game_exposures = {}

    for gid, bets in by_game.items():
        game_total = sum(b.get('units', 0) for b in bets if b.get('units') is not None)
        game_exposures[gid] = game_total

        # Check all pairs within same game
        for i, bet1 in enumerate(bets):
            for j, bet2 in enumerate(bets):
                if j <= i:
                    continue
                bt1 = bet1.get('bet_type', '')
                bt2 = bet2.get('bet_type', '')
                corr = get_correlation(bt1, bt2, same_game=True)
                if abs(corr) > 0.05:
                    u1 = bet1.get('units', 0) or 0
                    u2 = bet2.get('units', 0) or 0
                    correlated_exposure += abs(corr) * min(u1, u2)
                    correlation_pairs.append({
                        'game_id': gid,
                        'bet_type_1': bt1,
                        'bet_type_2': bt2,
                        'correlation': corr,
                        'units_1': u1,
                        'units_2': u2,
                    })

    max_single_game_exposure = max(game_exposures.values()) if game_exposures else 0.0

    return {
        'total_units': round(total_units, 3),
        'correlated_units': round(correlated_exposure, 3),
        'by_game': {
            gid: {
                'bets': bets,
                'game_total_units': game_exposures.get(gid, 0.0),
            }
            for gid, bets in by_game.items()
        },
        'max_single_game_exposure': round(max_single_game_exposure, 3),
        'correlation_pairs': correlation_pairs,
    }


def warn_correlated_exposure(
    open_bets: List[Dict[str, Any]],
    new_bet: Dict[str, Any],
) -> Optional[str]:
    """
    Check whether adding new_bet to open_bets creates a high-correlation warning.
    Returns a warning string if problematic, else None.

    Checks:
    1. Direct opposite bet in same game (corr = -1.0 or 1.0)
    2. High correlation (|corr| >= 0.60) within same game
    3. Total same-game units would exceed 5u
    """
    if not new_bet:
        return None

    new_gid = new_bet.get('game_id', '')
    new_type = new_bet.get('bet_type', '')
    new_units = new_bet.get('units', 0) or 0

    warnings = []

    same_game_bets = [b for b in open_bets if b.get('game_id') == new_gid]

    for existing in same_game_bets:
        ex_type = existing.get('bet_type', '')
        corr = get_correlation(new_type, ex_type, same_game=True)

        if corr == 1.0:
            warnings.append(
                f'IDENTICAL bet already open: {new_type} on game {new_gid} '
                f'(corr=1.0). This is a duplicate bet.'
            )
        elif corr == -1.0:
            warnings.append(
                f'OPPOSITE side already open: {ex_type} vs {new_type} on game {new_gid} '
                f'(corr=-1.0). These bets cancel each other out.'
            )
        elif abs(corr) >= 0.60:
            warnings.append(
                f'HIGH correlation ({corr:.2f}) between {new_type} and existing {ex_type} '
                f'on game {new_gid}. Portfolio sizing may be inflated.'
            )

    # Check total same-game exposure
    same_game_units = sum(b.get('units', 0) or 0 for b in same_game_bets)
    if same_game_units + new_units > 5.0:
        warnings.append(
            f'Total exposure on game {new_gid} would be '
            f'{same_game_units + new_units:.1f}u (threshold: 5.0u).'
        )

    if warnings:
        return ' | '.join(warnings)
    return None
