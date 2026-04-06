"""
bill_james.py — Pure sabermetric formula implementations.
All functions are stateless and have no side effects.
"""
import math
import numpy as np


def pythagorean_win_pct(runs_scored: float, runs_allowed: float, exponent: float = 1.83) -> float:
    """Bill James Pythagorean expectation."""
    if runs_scored <= 0 and runs_allowed <= 0:
        return 0.5
    rs_exp = runs_scored ** exponent
    ra_exp = runs_allowed ** exponent
    denom  = rs_exp + ra_exp
    if denom == 0:
        return 0.5
    return rs_exp / denom


def base_runs(singles: float, doubles: float, triples: float, hr: float,
              bb: float, hbp: float, sf: float, ab: float, k: float) -> float:
    """
    Smyth BaseRuns formula — estimates true runs from raw offensive components.
    Formula: (A * B) / (B + C) + D
    where:
      A = on-base factor
      B = advancement factor
      C = base-clogging factor
      D = home runs
    """
    hits     = singles + doubles + triples + hr
    pa_approx = ab + bb + hbp + sf

    # A: baserunners
    A = hits + bb + hbp - hr

    # B: advancement
    # Smyth's full formula for B
    B = (
        1.4 * (singles + doubles * 1.5 + triples * 2.0 + bb * 0.5 + hbp * 0.5)
        - 0.6 * hits
        - 3.0 * hr
        + 0.1 * (bb + hbp)
    )
    B = max(B, 0.01)

    # C: outs
    outs = ab - hits + k
    C    = max(outs, 0.01)

    # D: home runs score directly
    D = hr

    return (A * B) / (B + C) + D


def babip(h: float, hr: float, ab: float, k: float, sf: float) -> float:
    """Batting Average on Balls in Play."""
    numerator   = h - hr
    denominator = ab - k - hr + sf
    if denominator <= 0:
        return 0.300  # league average fallback
    return numerator / denominator


def fip(er: float, bb: float, hbp: float, k: float, hr: float,
        ip: float, fip_constant: float = 3.10) -> float:
    """Fielding Independent Pitching."""
    if ip <= 0:
        return 4.50  # league average fallback
    return ((13 * hr + 3 * (bb + hbp) - 2 * k) / ip) + fip_constant


def xfip(er: float, bb: float, hbp: float, k: float, fb: float, ip: float,
         league_hr_fb: float = 0.105, fip_constant: float = 3.10) -> float:
    """Expected FIP normalizing HR/FB rate to league average."""
    if ip <= 0:
        return 4.50
    expected_hr = fb * league_hr_fb
    return ((13 * expected_hr + 3 * (bb + hbp) - 2 * k) / ip) + fip_constant


def woba(bb: float, hbp: float, singles: float, doubles: float, triples: float,
         hr: float, ab: float, sf: float, intentional_bb: float = 0.0,
         w_bb: float  = 0.69,
         w_hbp: float = 0.72,
         w_1b: float  = 0.88,
         w_2b: float  = 1.24,
         w_3b: float  = 1.56,
         w_hr: float  = 2.01) -> float:
    """Weighted On-Base Average with standard linear weights."""
    numerator   = (w_bb * bb + w_hbp * hbp + w_1b * singles +
                   w_2b * doubles + w_3b * triples + w_hr * hr)
    denominator = ab + bb - intentional_bb + sf + hbp
    if denominator <= 0:
        return 0.320  # league average fallback
    return numerator / denominator


def kelly_criterion(model_prob: float, decimal_odds: float,
                    fraction: float = 0.25) -> float:
    """
    Fractional Kelly bet sizing.
    Returns fraction of bankroll to wager; 0 if no edge.
    """
    if decimal_odds <= 1.0:
        return 0.0
    b = decimal_odds - 1.0
    q = 1.0 - model_prob
    full_kelly = (b * model_prob - q) / b
    return max(0.0, full_kelly * fraction)


def edge(model_prob: float, market_prob: float) -> float:
    """Raw edge: model probability minus market no-vig probability."""
    return model_prob - market_prob


def clv(bet_odds_american: int, closing_odds_american: int) -> float:
    """
    Closing Line Value — positive means you got better odds than closing line.
    Measured as difference in implied probabilities (closing minus bet).
    Positive CLV = you got the better number.
    """
    from pipeline.fetch_odds import implied_probability
    bet_prob   = implied_probability(bet_odds_american)
    close_prob = implied_probability(closing_odds_american)
    # If closing line is more favorable to the house (higher implied prob),
    # you beat the close — that's positive CLV
    return close_prob - bet_prob


def wrc_plus(woba_val: float, league_woba: float = 0.320,
             woba_scale: float = 1.15, park_factor: float = 1.0,
             league_runs_pa: float = 0.115) -> float:
    """
    wRC+ (Weighted Runs Created Plus), park and league adjusted.
    100 = league average; >100 = above average.
    """
    if park_factor <= 0:
        park_factor = 1.0
    wrc_per_pa  = ((woba_val - league_woba) / woba_scale + league_runs_pa) / park_factor
    league_wrc  = league_runs_pa
    if league_wrc <= 0:
        return 100.0
    return (wrc_per_pa / league_wrc) * 100.0


def iso(slg: float, avg: float) -> float:
    """Isolated Power = SLG - AVG."""
    return max(0.0, slg - avg)


def run_expectancy_delta(events: list) -> float:
    """
    Simplified run expectancy for a sequence of events.
    Uses 2013 Fangraphs RE24 matrix (approximate).
    events: list of strings like '1B', '2B', '3B', 'HR', 'BB', 'K', 'OUT'
    Returns estimated runs generated.
    """
    runs = 0.0
    for ev in events:
        if ev == "HR":
            runs += 1.4
        elif ev == "3B":
            runs += 1.0
        elif ev == "2B":
            runs += 0.7
        elif ev == "1B":
            runs += 0.45
        elif ev == "BB":
            runs += 0.33
        elif ev == "HBP":
            runs += 0.35
    return runs
