import numpy as np
import pandas as pd
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import KELLY_FRACTION, MAX_BET_UNITS, VARIANCE_SIM_ITERATIONS


def project_bankroll(
    starting_bankroll_dollars: float,
    win_rate: float,
    avg_edge: float,
    kelly_fraction: float = KELLY_FRACTION,
    bets_per_week: int = 15,
    n_weeks: int = 78,
    n_simulations: int = VARIANCE_SIM_ITERATIONS,
) -> dict:
    """
    Monte Carlo bankroll projection over n_weeks.

    Parameters
    ----------
    starting_bankroll_dollars : float
        Starting dollar bankroll.
    win_rate : float
        Expected win rate (e.g. 0.54 for 54%).
    avg_edge : float
        Average edge per bet as decimal (e.g. 0.04 for 4%).
    kelly_fraction : float
        Kelly fraction multiplier (default KELLY_FRACTION).
    bets_per_week : int
        Number of bets placed per week.
    n_weeks : int
        Number of weeks to simulate.
    n_simulations : int
        Number of Monte Carlo paths.

    Returns
    -------
    dict with:
        weeks, p10_trajectory, p50_trajectory, p90_trajectory,
        p50_final, p10_final, p90_final,
        prob_double, prob_ruin,
        expected_unit_size_12mo,
        interpretation
    """
    rng = np.random.default_rng(seed=42)
    n_total_bets = bets_per_week * n_weeks

    # Derive average decimal odds from edge and win_rate
    # edge = win_rate * (odds - 1) - (1 - win_rate)
    # So: odds - 1 = (edge + 1 - win_rate) / win_rate
    # avg_decimal_odds = 1 + (edge + 1 - win_rate) / win_rate
    if win_rate <= 0 or win_rate >= 1:
        raise ValueError('win_rate must be between 0 and 1 exclusive.')
    loss_rate = 1.0 - win_rate
    avg_decimal_odds = 1.0 + (avg_edge + loss_rate) / win_rate
    b = avg_decimal_odds - 1.0

    # Fractional Kelly
    full_kelly = (b * win_rate - loss_rate) / b
    frac_kelly = kelly_fraction * max(full_kelly, 0.0)
    # Cap at MAX_BET_UNITS expressed as fraction of bankroll (1 unit = 1%)
    frac_kelly = min(frac_kelly, MAX_BET_UNITS / 100.0)

    # Simulate n_simulations paths of n_total_bets bets
    # outcomes[i,j] = 1 (win) or 0 (loss) for sim i, bet j
    outcomes = rng.random((n_simulations, n_total_bets)) < win_rate

    # Compute cumulative bankroll multipliers
    # Each bet: if win, multiply by (1 + frac_kelly * b), else (1 - frac_kelly)
    win_mult = 1.0 + frac_kelly * b
    loss_mult = 1.0 - frac_kelly

    # log returns for numerical stability
    log_win = np.log(win_mult) if win_mult > 0 else -np.inf
    log_loss = np.log(loss_mult) if loss_mult > 0 else -np.inf

    log_returns = np.where(outcomes, log_win, log_loss)  # shape (n_sims, n_bets)
    cumulative_log = np.cumsum(log_returns, axis=1)       # shape (n_sims, n_bets)

    # Bankroll in dollars at each bet
    bankroll_paths = starting_bankroll_dollars * np.exp(cumulative_log)  # (n_sims, n_bets)

    # Reshape to weekly snapshots (sample once per week)
    weekly_indices = [min(bets_per_week * (w + 1) - 1, n_total_bets - 1) for w in range(n_weeks)]
    weekly_bankrolls = bankroll_paths[:, weekly_indices]  # (n_sims, n_weeks)

    weeks = list(range(1, n_weeks + 1))
    p10_trajectory = np.percentile(weekly_bankrolls, 10, axis=0).tolist()
    p50_trajectory = np.percentile(weekly_bankrolls, 50, axis=0).tolist()
    p90_trajectory = np.percentile(weekly_bankrolls, 90, axis=0).tolist()

    final_bankrolls = bankroll_paths[:, -1]
    p10_final = float(np.percentile(final_bankrolls, 10))
    p50_final = float(np.percentile(final_bankrolls, 50))
    p90_final = float(np.percentile(final_bankrolls, 90))

    prob_double = float(np.mean(final_bankrolls >= 2.0 * starting_bankroll_dollars))
    ruin_threshold = starting_bankroll_dollars * 0.10  # <10% = ruin
    prob_ruin = float(np.mean(np.min(bankroll_paths, axis=1) <= ruin_threshold))

    # Expected unit size at 12 months (~52 weeks)
    weeks_52_idx = min(52, n_weeks) - 1
    median_52wk = float(np.percentile(weekly_bankrolls[:, weeks_52_idx], 50))
    expected_unit_size_12mo = median_52wk / 100.0  # 1 unit = 1% of bankroll

    interpretation = _projector_interpretation(
        start=starting_bankroll_dollars,
        win_rate=win_rate,
        edge=avg_edge,
        weeks=n_weeks,
        p50_final=p50_final,
        prob_double=prob_double,
    )

    return {
        'weeks': weeks,
        'p10_trajectory': [round(v, 2) for v in p10_trajectory],
        'p50_trajectory': [round(v, 2) for v in p50_trajectory],
        'p90_trajectory': [round(v, 2) for v in p90_trajectory],
        'p50_final': round(p50_final, 2),
        'p10_final': round(p10_final, 2),
        'p90_final': round(p90_final, 2),
        'prob_double': round(prob_double, 4),
        'prob_ruin': round(prob_ruin, 4),
        'expected_unit_size_12mo': round(expected_unit_size_12mo, 2),
        'starting_bankroll_dollars': starting_bankroll_dollars,
        'win_rate': win_rate,
        'avg_edge': avg_edge,
        'kelly_fraction': kelly_fraction,
        'bets_per_week': bets_per_week,
        'n_weeks': n_weeks,
        'n_simulations': n_simulations,
        'interpretation': interpretation,
    }


def _projector_interpretation(
    start: float,
    win_rate: float,
    edge: float,
    weeks: int,
    p50_final: float,
    prob_double: float,
) -> str:
    """
    Return a natural language interpretation of the bankroll projection.
    """
    growth_pct = ((p50_final - start) / start) * 100.0
    months = round(weeks / 4.33, 1)

    if growth_pct >= 100:
        growth_desc = f'more than doubling to ${p50_final:,.0f}'
    elif growth_pct >= 50:
        growth_desc = f'growing {growth_pct:.0f}% to ${p50_final:,.0f}'
    elif growth_pct >= 0:
        growth_desc = f'modest growth of {growth_pct:.0f}% to ${p50_final:,.0f}'
    else:
        growth_desc = f'declining {abs(growth_pct):.0f}% to ${p50_final:,.0f}'

    double_str = f'{prob_double*100:.0f}% chance of doubling'
    edge_pct = edge * 100

    lines = [
        f'Starting with ${start:,.0f} at a {win_rate*100:.1f}% win rate with {edge_pct:.1f}% avg edge:',
        f'Over {months:.0f} months ({weeks} weeks), median outcome is {growth_desc}.',
        f'There is a {double_str} your bankroll over this period.',
        f'At {edge_pct:.1f}% edge, the model shows {"positive" if edge > 0 else "negative"} long-run expectation.',
    ]
    if prob_double < 0.30:
        lines.append('Warning: low probability of doubling suggests edge may be thin or variance is high.')
    if win_rate < 0.52:
        lines.append('Note: win rate below 52% requires careful line shopping to maintain positive EV.')

    return ' '.join(lines)


def recommended_starting_bankroll(target_bet_dollars: float) -> float:
    """
    Given a desired dollar amount per bet unit, return the recommended starting bankroll.
    1 unit = 1% of bankroll, so bankroll = target_bet_dollars * 100.
    """
    return target_bet_dollars * 100.0
