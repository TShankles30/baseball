"""
clv.py — Closing Line Value analysis and model validity checks.
"""
import pandas as pd
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.bill_james import clv as calc_clv_single
from pipeline.fetch_odds import implied_probability


def calculate_clv(bet_odds: int, closing_odds: int) -> float:
    """
    Closing Line Value. Positive = you got better odds than closing line.
    Delegates to bill_james.clv.
    """
    return calc_clv_single(bet_odds, closing_odds)


def clv_report(bets_df: pd.DataFrame) -> dict:
    """
    Summarize CLV distribution, correlation with outcomes, and rolling avg.
    Returns a dict with summary stats.
    """
    if bets_df is None or bets_df.empty:
        return {"error": "No bet data available"}

    settled = bets_df[
        (bets_df["result"] != "PENDING") &
        (bets_df["clv"].notna())
    ].copy()

    if settled.empty:
        return {"error": "No settled bets with CLV data"}

    clv_vals = settled["clv"].values
    outcomes = (settled["result"] == "WIN").astype(int).values

    report = {
        "n_bets":       len(settled),
        "avg_clv":      round(float(np.mean(clv_vals)), 4),
        "median_clv":   round(float(np.median(clv_vals)), 4),
        "std_clv":      round(float(np.std(clv_vals)), 4),
        "positive_clv_pct": round(float((clv_vals > 0).mean() * 100), 2),
        "pct_90":       round(float(np.percentile(clv_vals, 90)), 4),
        "pct_10":       round(float(np.percentile(clv_vals, 10)), 4),
    }

    # Correlation with win outcomes
    if len(clv_vals) > 5:
        corr = float(np.corrcoef(clv_vals, outcomes)[0, 1])
        report["clv_win_correlation"] = round(corr, 4)

    # Rolling CLV (if date info available)
    if "bet_date" in settled.columns:
        settled = settled.sort_values("bet_date")
        settled["rolling_avg_clv"] = (
            settled["clv"].expanding().mean().round(4)
        )
        report["rolling_clv"] = settled[["bet_date", "rolling_avg_clv"]].to_dict("records")

    # CLV by bet type
    if "bet_type" in settled.columns:
        report["by_type"] = (
            settled.groupby("bet_type")["clv"]
            .agg(mean="mean", count="count")
            .round(4)
            .to_dict()
        )

    return report


def is_model_valid(bets_df: pd.DataFrame, min_bets: int = 50) -> dict:
    """
    Validates whether the model has demonstrated real long-run edge.
    Criteria: avg CLV > 0 over at least min_bets settled bets.
    Returns dict with is_valid bool and supporting stats.
    """
    if bets_df is None or bets_df.empty:
        return {"is_valid": False, "reason": "No bet data", "n_bets": 0}

    settled = bets_df[
        (bets_df["result"] != "PENDING") &
        (bets_df["clv"].notna())
    ]

    n = len(settled)
    if n < min_bets:
        return {
            "is_valid": False,
            "reason":   f"Insufficient sample: {n} bets (need {min_bets})",
            "n_bets":   n,
            "avg_clv":  round(float(settled["clv"].mean()), 4) if n > 0 else None,
        }

    avg_clv = float(settled["clv"].mean())
    std_clv = float(settled["clv"].std())
    se      = std_clv / np.sqrt(n)
    z_score = avg_clv / se if se > 0 else 0.0

    is_valid = avg_clv > 0 and z_score > 1.65  # 95% one-tailed confidence

    return {
        "is_valid":  is_valid,
        "n_bets":    n,
        "avg_clv":   round(avg_clv, 4),
        "std_clv":   round(std_clv, 4),
        "z_score":   round(z_score, 3),
        "confidence": "95%+" if z_score > 1.65 else f"{min(99, int(50 + abs(z_score) * 34))}%",
        "reason":    "Positive CLV with statistical significance" if is_valid
                     else "Avg CLV not significantly positive",
    }
