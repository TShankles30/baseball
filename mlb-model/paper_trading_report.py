#!/usr/bin/env python3
"""
Paper Trading Readiness Report.
Run to assess readiness to switch PAPER_TRADING_MODE = False.

Usage: python paper_trading_report.py
"""
import os, sys, pandas as pd
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PAPER_TRADING_MIN_WEEKS


def generate_paper_trading_report(bets_df: pd.DataFrame) -> dict:
    """
    Assess paper trading performance and readiness to go live.

    Parameters
    ----------
    bets_df : pd.DataFrame
        Paper bets dataframe. Expected columns:
        bet_date, clv, bet_type, result (win/loss/push), stake, pnl,
        lineup_confirmed, odds_snapshot_taken, pipeline_error_flag

    Returns
    -------
    dict with readiness metrics and recommendation.
    """
    SEP = "=" * 60

    # ── Basic counts ────────────────────────────────────────────────
    n_paper_bets = len(bets_df)

    # Weeks of paper trading
    if n_paper_bets > 0 and 'bet_date' in bets_df.columns:
        bets_df['bet_date'] = pd.to_datetime(bets_df['bet_date'])
        date_range_days = (bets_df['bet_date'].max() - bets_df['bet_date'].min()).days
        weeks_paper_trading = max(date_range_days / 7.0, 0)
    else:
        weeks_paper_trading = 0.0

    # ── CLV metrics ─────────────────────────────────────────────────
    if 'clv' in bets_df.columns and n_paper_bets > 0:
        avg_clv_vs_benchmark = float(bets_df['clv'].mean())
        if 'bet_type' in bets_df.columns:
            avg_clv_by_bet_type = bets_df.groupby('bet_type')['clv'].mean().to_dict()
        else:
            avg_clv_by_bet_type = {}
    else:
        avg_clv_vs_benchmark = 0.0
        avg_clv_by_bet_type = {}

    # ── Win rate & ROI ──────────────────────────────────────────────
    if 'result' in bets_df.columns and n_paper_bets > 0:
        settled = bets_df[bets_df['result'].isin(['win', 'loss'])]
        win_rate = float((settled['result'] == 'win').mean()) if len(settled) > 0 else 0.0
    else:
        win_rate = 0.0

    if 'pnl' in bets_df.columns and 'stake' in bets_df.columns and n_paper_bets > 0:
        total_stake = bets_df['stake'].sum()
        total_pnl = bets_df['pnl'].sum()
        roi = float(total_pnl / total_stake) if total_stake > 0 else 0.0
    else:
        roi = 0.0

    # ── Error detection ─────────────────────────────────────────────
    if 'pipeline_error_flag' in bets_df.columns:
        pipeline_errors_detected = int(bets_df['pipeline_error_flag'].sum())
    else:
        pipeline_errors_detected = 0

    # ── Lineup / odds completeness ──────────────────────────────────
    if 'lineup_confirmed' in bets_df.columns and n_paper_bets > 0:
        lineup_feed_working = float(bets_df['lineup_confirmed'].mean()) >= 0.80
    else:
        lineup_feed_working = False

    if 'odds_snapshot_taken' in bets_df.columns and n_paper_bets > 0:
        odds_snapshots_complete = float(bets_df['odds_snapshot_taken'].mean()) >= 0.90
    else:
        odds_snapshots_complete = False

    # ── Readiness checklist ─────────────────────────────────────────
    readiness_checklist = {
        'min_weeks_completed':   weeks_paper_trading >= PAPER_TRADING_MIN_WEEKS,
        'min_bets_logged':       n_paper_bets >= 50,
        'positive_avg_clv':      avg_clv_vs_benchmark > 0,
        'no_pipeline_errors':    pipeline_errors_detected == 0,
        'lineup_feed_working':   lineup_feed_working,
        'odds_snapshots_complete': odds_snapshots_complete,
    }

    checks_passed = sum(readiness_checklist.values())
    total_checks  = len(readiness_checklist)

    # ── Recommendation ──────────────────────────────────────────────
    if avg_clv_vs_benchmark < -0.01 or pipeline_errors_detected > 5:
        recommendation = 'MODEL_ISSUES_DETECTED'
    elif checks_passed == total_checks:
        recommendation = 'READY_TO_GO_LIVE'
    else:
        recommendation = 'CONTINUE_PAPER_TRADING'

    result = {
        'n_paper_bets':           n_paper_bets,
        'weeks_paper_trading':    round(weeks_paper_trading, 1),
        'avg_clv_vs_benchmark':   round(avg_clv_vs_benchmark, 4),
        'avg_clv_by_bet_type':    {k: round(v, 4) for k, v in avg_clv_by_bet_type.items()},
        'win_rate':               round(win_rate, 4),
        'roi':                    round(roi, 4),
        'pipeline_errors_detected': pipeline_errors_detected,
        'recommendation':         recommendation,
        'readiness_checklist':    readiness_checklist,
    }

    # ── Print formatted report ──────────────────────────────────────
    print("\n" + SEP)
    print("  MLB MODEL v5 — PAPER TRADING READINESS REPORT")
    print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(SEP)

    print(f"\n  Paper bets logged    : {n_paper_bets}")
    print(f"  Weeks of paper data  : {weeks_paper_trading:.1f} (minimum: {PAPER_TRADING_MIN_WEEKS})")
    print(f"  Win rate             : {win_rate:.1%}")
    print(f"  ROI                  : {roi:+.2%}")
    print(f"  Avg CLV vs benchmark : {avg_clv_vs_benchmark:+.4f}")
    print(f"  Pipeline errors      : {pipeline_errors_detected}")

    if avg_clv_by_bet_type:
        print("\n  CLV by bet type:")
        for btype, clv in avg_clv_by_bet_type.items():
            print(f"    {btype:<20} {clv:+.4f}")

    print(f"\n  Readiness checklist ({checks_passed}/{total_checks} passed):")
    check_labels = {
        'min_weeks_completed':     f"Min {PAPER_TRADING_MIN_WEEKS} weeks of paper trading",
        'min_bets_logged':         "At least 50 bets logged",
        'positive_avg_clv':        "Positive average CLV vs benchmark",
        'no_pipeline_errors':      "No pipeline errors detected",
        'lineup_feed_working':     "Lineup feed working (>= 80% confirmed)",
        'odds_snapshots_complete': "Odds snapshots complete (>= 90%)",
    }
    for key, label in check_labels.items():
        mark = "✓" if readiness_checklist[key] else "✗"
        print(f"    {mark} {label}")

    print(f"\n  RECOMMENDATION: {recommendation}")
    if recommendation == 'READY_TO_GO_LIVE':
        print("  All checks passed. You may set PAPER_TRADING_MODE = False in config.py.")
    elif recommendation == 'MODEL_ISSUES_DETECTED':
        print("  ⚠  Model issues detected. Do NOT go live. Investigate CLV and errors.")
    else:
        print(f"  Continue paper trading. {total_checks - checks_passed} check(s) remaining.")

    print("\n" + SEP + "\n")

    return result


if __name__ == '__main__':
    # Load paper bets from database
    try:
        from tracker.bets import get_bets_df
        paper_bets = get_bets_df(paper_only=True)
        if len(paper_bets) == 0:
            print("No paper bets found in database. Run the pipeline first.")
            sys.exit(0)
        generate_paper_trading_report(paper_bets)
    except ImportError as e:
        print(f"Import error: {e}")
        print("Ensure tracker/bets.py exists and DATABASE_URL is configured in .env")
        sys.exit(1)
    except Exception as e:
        print(f"Error generating report: {e}")
        raise
