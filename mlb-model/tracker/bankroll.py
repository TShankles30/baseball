import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math
from datetime import datetime, date
from typing import List, Dict, Optional, Tuple, Any

from config import (
    KELLY_FRACTION,
    MAX_BET_UNITS,
    MAX_SIMULTANEOUS_EXPOSURE,
    DAILY_LOSS_LIMIT_UNITS,
    PAPER_TRADING_MODE,
    CORRELATION_MATRIX,
)
from tracker.db import get_session, Bet, PaperBet


def single_bet_kelly(
    model_prob: float,
    decimal_odds: float,
    fraction: float = KELLY_FRACTION,
) -> float:
    """
    Compute fractional Kelly criterion for a single bet.
    f* = fraction * (b*p - q) / b
    where b = decimal_odds - 1, p = model_prob, q = 1 - p.
    Returns fraction of bankroll to bet (capped at 0; negative = no bet).
    """
    b = decimal_odds - 1.0
    p = model_prob
    q = 1.0 - p
    if b <= 0:
        return 0.0
    full_kelly = (b * p - q) / b
    if full_kelly <= 0:
        return 0.0
    return fraction * full_kelly


def portfolio_kelly(
    bets: List[Dict[str, Any]],
    correlation_matrix: Optional[Dict] = None,
) -> List[Dict[str, Any]]:
    """
    Portfolio Kelly sizing for a set of simultaneous bets.

    Each bet dict must have:
      - model_prob: float
      - decimal_odds: float
      - bet_type: str
      - game_id: str

    Applies:
      1. Individual Kelly sizing
      2. sqrt(N) downscale for simultaneous exposure
      3. Correlation penalty between same-game bets
      4. MAX_SIMULTANEOUS_EXPOSURE cap per bet
      5. MAX_BET_UNITS hard cap

    Returns list of result dicts with 'kelly_fraction', 'recommended_units',
    'correlation_penalty', 'raw_kelly'.
    """
    if correlation_matrix is None:
        correlation_matrix = CORRELATION_MATRIX

    n = len(bets)
    if n == 0:
        return []

    sqrt_n_factor = 1.0 / math.sqrt(n) if n > 1 else 1.0
    results = []

    for i, bet in enumerate(bets):
        raw_kelly = single_bet_kelly(bet['model_prob'], bet['decimal_odds'])

        # Apply sqrt(N) portfolio adjustment
        adjusted = raw_kelly * sqrt_n_factor

        # Correlation penalty: check against all other bets in the portfolio
        corr_penalty = 0.0
        same_game_bets = [
            b for j, b in enumerate(bets)
            if j != i and b['game_id'] == bet['game_id']
        ]
        for other in same_game_bets:
            key = (bet['bet_type'], other['bet_type'])
            rev_key = (other['bet_type'], bet['bet_type'])
            corr = correlation_matrix.get(key, correlation_matrix.get(rev_key, 0.0))
            # Reduce sizing proportional to correlation
            corr_penalty += abs(corr) * 0.05  # 5% reduction per unit of correlation

        corr_penalty = min(corr_penalty, 0.50)  # cap at 50% reduction
        adjusted = adjusted * (1.0 - corr_penalty)

        # Cap at MAX_SIMULTANEOUS_EXPOSURE per bet
        adjusted = min(adjusted, MAX_SIMULTANEOUS_EXPOSURE)

        # Convert fraction of bankroll to units (assume 1 unit = 1% of bankroll)
        recommended_units = adjusted * 100.0
        # Cap at MAX_BET_UNITS
        recommended_units = min(recommended_units, MAX_BET_UNITS)
        recommended_units = max(recommended_units, 0.0)

        results.append({
            'game_id': bet['game_id'],
            'bet_type': bet['bet_type'],
            'model_prob': bet['model_prob'],
            'decimal_odds': bet['decimal_odds'],
            'raw_kelly': round(raw_kelly, 6),
            'kelly_fraction': round(adjusted, 6),
            'correlation_penalty': round(corr_penalty, 4),
            'recommended_units': round(recommended_units, 3),
        })

    return results


def check_bet_allowed(
    units_requested: float,
    current_bankroll_units: float,
    open_bets_units: float,
) -> Tuple[bool, str]:
    """
    Three guardrail checks:
    1. Single bet cap: units_requested <= MAX_BET_UNITS
    2. Daily loss limit: today's losses must not exceed DAILY_LOSS_LIMIT_UNITS
    3. Simultaneous exposure: (open_bets_units + units_requested) / current_bankroll_units
       must not exceed MAX_SIMULTANEOUS_EXPOSURE * 10 (total portfolio cap ~10x single)

    Returns (allowed: bool, reason: str).
    """
    # Guardrail 1: single bet cap
    if units_requested > MAX_BET_UNITS:
        return (
            False,
            f'Single bet cap exceeded: requested {units_requested:.2f}u > max {MAX_BET_UNITS:.2f}u',
        )

    # Guardrail 2: daily loss limit
    if is_betting_paused():
        return (
            False,
            f'Daily loss limit of {DAILY_LOSS_LIMIT_UNITS:.1f}u reached. Betting paused for today.',
        )

    # Guardrail 3: simultaneous exposure
    if current_bankroll_units > 0:
        total_exposure = open_bets_units + units_requested
        exposure_pct = total_exposure / current_bankroll_units
        # Allow up to MAX_SIMULTANEOUS_EXPOSURE * 100 units total exposure
        max_total_pct = MAX_SIMULTANEOUS_EXPOSURE * 10  # e.g. 10 * 10% = 100%
        if exposure_pct > max_total_pct:
            return (
                False,
                f'Simultaneous exposure too high: {exposure_pct*100:.1f}% > {max_total_pct*100:.1f}% limit',
            )

    return (True, 'OK')


def is_betting_paused() -> bool:
    """
    Check if today's realized losses exceed DAILY_LOSS_LIMIT_UNITS.
    Queries settled bets from today (LOSS results) and sums units lost.
    """
    session = get_session()
    try:
        today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        ModelClass = PaperBet if PAPER_TRADING_MODE else Bet

        rows = (
            session.query(ModelClass)
            .filter(
                ModelClass.settled_at >= today_start,
                ModelClass.result == 'LOSS',
            )
            .all()
        )

        total_loss = sum(r.units for r in rows if r.units is not None)
        return total_loss >= DAILY_LOSS_LIMIT_UNITS
    finally:
        session.close()


def get_current_bankroll_units() -> float:
    """
    Compute current bankroll in units from the DB.
    Starting bankroll = 100 units.
    Adjusts for settled bets: WIN adds (units * (decimal_odds - 1)), LOSS subtracts units.
    """
    session = get_session()
    try:
        starting_units = 100.0
        ModelClass = PaperBet if PAPER_TRADING_MODE else Bet

        rows = session.query(ModelClass).filter(
            ModelClass.result.in_(['WIN', 'LOSS', 'PUSH'])
        ).all()

        pnl = 0.0
        for r in rows:
            if r.result == 'WIN' and r.odds is not None and r.units is not None:
                if r.odds > 0:
                    dec = (r.odds / 100.0) + 1.0
                else:
                    dec = (100.0 / abs(r.odds)) + 1.0
                pnl += r.units * (dec - 1.0)
            elif r.result == 'LOSS' and r.units is not None:
                pnl -= r.units

        return starting_units + pnl
    finally:
        session.close()


def get_portfolio_recommendation(
    value_bets_today: List[Dict[str, Any]],
    open_bets: List[Dict[str, Any]],
    bankroll_units: float,
) -> List[Dict[str, Any]]:
    """
    Run portfolio_kelly on the combined list of value bets for today,
    filtered by guardrail checks using current open_bets exposure.

    value_bets_today: list of dicts with model_prob, decimal_odds, bet_type, game_id, edge
    open_bets: list of currently open bet dicts (unsettled)
    bankroll_units: current bankroll in units

    Returns list of recommended bet dicts with sizing.
    """
    if not value_bets_today:
        return []

    # Ensure required keys present
    valid_bets = []
    for b in value_bets_today:
        if all(k in b for k in ('model_prob', 'decimal_odds', 'bet_type', 'game_id')):
            valid_bets.append(b)

    if not valid_bets:
        return []

    # Run portfolio Kelly
    sized = portfolio_kelly(valid_bets)

    # Current open exposure
    open_units = sum(b.get('units', 0) for b in open_bets if b.get('units') is not None)

    recommendations = []
    for bet_result in sized:
        recommended_units = bet_result['recommended_units']
        if recommended_units <= 0:
            continue

        allowed, reason = check_bet_allowed(
            units_requested=recommended_units,
            current_bankroll_units=bankroll_units,
            open_bets_units=open_units,
        )

        bet_result['allowed'] = allowed
        bet_result['reason'] = reason
        if allowed:
            open_units += recommended_units  # track incremental exposure

        recommendations.append(bet_result)

    return recommendations
