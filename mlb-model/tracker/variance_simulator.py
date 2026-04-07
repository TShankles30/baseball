import numpy as np
from config import VARIANCE_SIM_ITERATIONS


def simulate_variance(
    win_rate: float,
    n_bets: int,
    units_per_bet: float,
    avg_odds: int = -110,
    n_simulations: int = VARIANCE_SIM_ITERATIONS,
) -> dict:
    """
    Monte Carlo variance simulation for a fixed betting strategy.

    Parameters
    ----------
    win_rate : float
        Probability of winning each bet (e.g. 0.54).
    n_bets : int
        Total number of bets to simulate in each run.
    units_per_bet : float
        Flat bet size in units.
    avg_odds : int
        Average American odds (negative = favorite, e.g. -110).
    n_simulations : int
        Number of Monte Carlo paths (default VARIANCE_SIM_ITERATIONS).

    Returns
    -------
    dict:
      - p5_bankroll_change: 5th percentile bankroll change (units)
      - p50_bankroll_change: median bankroll change (units)
      - p95_bankroll_change: 95th percentile bankroll change (units)
      - prob_losing_streak_10: probability of hitting a 10+ bet losing streak
      - expected_max_drawdown_pct: expected worst drawdown as % of starting bankroll
      - prob_drawdown_20pct: probability of hitting a 20%+ drawdown
    """
    if win_rate <= 0 or win_rate >= 1:
        raise ValueError('win_rate must be between 0 and 1 exclusive.')

    # Convert American odds to decimal payout per unit wagered
    if avg_odds > 0:
        win_payout = avg_odds / 100.0  # profit per unit wagered
    else:
        win_payout = 100.0 / abs(avg_odds)

    rng = np.random.default_rng(seed=0)

    # outcomes[i, j] = 1 (win) or 0 (loss) for simulation i, bet j
    outcomes = (rng.random((n_simulations, n_bets)) < win_rate).astype(float)

    # P&L per bet: win -> +units * win_payout, loss -> -units
    pnl_per_bet = np.where(
        outcomes == 1,
        units_per_bet * win_payout,
        -units_per_bet,
    )

    # Cumulative P&L
    cumulative_pnl = np.cumsum(pnl_per_bet, axis=1)  # (n_sims, n_bets)

    # Final bankroll change for each simulation
    final_pnl = cumulative_pnl[:, -1]  # (n_sims,)
    p5 = float(np.percentile(final_pnl, 5))
    p50 = float(np.percentile(final_pnl, 50))
    p95 = float(np.percentile(final_pnl, 95))

    # Drawdown analysis
    # Running maximum P&L (high-water mark)
    running_max = np.maximum.accumulate(cumulative_pnl, axis=1)
    drawdowns = running_max - cumulative_pnl  # positive = drawdown from peak
    max_drawdowns = np.max(drawdowns, axis=1)  # worst drawdown per sim

    # Assuming starting bankroll = 100 units
    starting_bankroll_units = 100.0
    max_drawdown_pct = max_drawdowns / starting_bankroll_units * 100.0
    expected_max_drawdown_pct = float(np.mean(max_drawdown_pct))
    prob_drawdown_20pct = float(np.mean(max_drawdown_pct >= 20.0))

    # Probability of hitting a losing streak of 10+
    prob_losing_streak_10 = float(np.mean(
        [_has_losing_streak(outcomes[i, :], 10) for i in range(n_simulations)]
    ))

    return {
        'p5_bankroll_change': round(p5, 3),
        'p50_bankroll_change': round(p50, 3),
        'p95_bankroll_change': round(p95, 3),
        'prob_losing_streak_10': round(prob_losing_streak_10, 4),
        'expected_max_drawdown_pct': round(expected_max_drawdown_pct, 2),
        'prob_drawdown_20pct': round(prob_drawdown_20pct, 4),
        'win_rate': win_rate,
        'n_bets': n_bets,
        'units_per_bet': units_per_bet,
        'avg_odds': avg_odds,
        'n_simulations': n_simulations,
    }


def max_consecutive_losses(outcomes: np.ndarray) -> int:
    """
    Return the maximum consecutive losing streak from a 1D outcomes array.
    outcomes: array of 1 (win) and 0 (loss).
    """
    max_streak = 0
    current_streak = 0
    for outcome in outcomes:
        if outcome == 0:
            current_streak += 1
            if current_streak > max_streak:
                max_streak = current_streak
        else:
            current_streak = 0
    return max_streak


def _has_losing_streak(outcomes: np.ndarray, min_streak: int) -> bool:
    """Return True if outcomes array contains a consecutive loss streak >= min_streak."""
    return max_consecutive_losses(outcomes) >= min_streak
