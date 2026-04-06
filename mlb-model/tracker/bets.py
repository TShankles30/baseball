"""
bets.py — High-level bet management functions.
"""
import pandas as pd
import numpy as np
from datetime import datetime, date
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker.db import (
    get_session, init_db, Bet, Game,
    insert_bet, update_bet_result, get_bankroll_summary
)
from pipeline.fetch_odds import american_to_decimal, implied_probability


def log_bet(game_id: int, bet_type: str, bet_odds: int,
            model_prob: float, units: float = 1.0,
            open_odds: int = None, edge_val: float = None,
            kelly_val: float = None, notes: str = "") -> dict:
    """Create a new PENDING bet record. Returns the saved bet as dict."""
    from pipeline.fetch_odds import implied_probability
    session = get_session()
    try:
        bet_data = {
            "game_id":         game_id,
            "bet_date":        date.today().isoformat(),
            "bet_type":        bet_type,
            "model_prob":      model_prob,
            "market_odds_open": open_odds or bet_odds,
            "market_odds_bet":  bet_odds,
            "market_odds_close": None,
            "edge":            edge_val,
            "kelly_fraction":  kelly_val,
            "bet_units":       units,
            "result":          "PENDING",
            "profit_units":    None,
            "clv":             None,
            "notes":           notes,
        }
        bet = insert_bet(session, bet_data)
        session.commit()
        return _bet_to_dict(bet)
    except Exception as e:
        session.rollback()
        raise e
    finally:
        session.close()


def settle_bet(bet_id: int, result: str, closing_odds: int = None) -> dict:
    """
    Settle a bet with WIN / LOSS / PUSH.
    Calculates CLV and profit_units.
    """
    result = result.upper()
    if result not in ("WIN", "LOSS", "PUSH"):
        raise ValueError(f"Invalid result: {result}. Must be WIN, LOSS, or PUSH")

    session = get_session()
    try:
        bet = update_bet_result(session, bet_id, result, closing_odds)
        session.commit()
        return _bet_to_dict(bet)
    except Exception as e:
        session.rollback()
        raise e
    finally:
        session.close()


def get_open_bets() -> pd.DataFrame:
    """Return all PENDING bets as a DataFrame."""
    session = get_session()
    try:
        bets = session.query(Bet).filter(Bet.result == "PENDING").all()
        return pd.DataFrame([_bet_to_dict(b) for b in bets])
    finally:
        session.close()


def get_bet_history(
    bet_type: str = None,
    result:   str = None,
    start_date: str = None,
    end_date:   str = None,
) -> pd.DataFrame:
    """Return filtered bet history as a DataFrame."""
    session = get_session()
    try:
        q = session.query(Bet)
        if bet_type:
            q = q.filter(Bet.bet_type == bet_type.upper())
        if result:
            q = q.filter(Bet.result == result.upper())
        if start_date:
            q = q.filter(Bet.bet_date >= start_date)
        if end_date:
            q = q.filter(Bet.bet_date <= end_date)
        bets = q.order_by(Bet.created_at.desc()).all()
        return pd.DataFrame([_bet_to_dict(b) for b in bets])
    finally:
        session.close()


def performance_by_bet_type() -> pd.DataFrame:
    """ROI, win rate, and avg CLV broken down by bet type."""
    df = get_bet_history()
    if df.empty:
        return pd.DataFrame()

    settled = df[df["result"] != "PENDING"].copy()
    if settled.empty:
        return pd.DataFrame()

    rows = []
    for btype, grp in settled.groupby("bet_type"):
        wins    = (grp["result"] == "WIN").sum()
        losses  = (grp["result"] == "LOSS").sum()
        pushes  = (grp["result"] == "PUSH").sum()
        total   = len(grp)
        wagered = grp["bet_units"].sum()
        profit  = grp["profit_units"].fillna(0).sum()
        clv_avg = grp["clv"].dropna().mean()

        rows.append({
            "bet_type":   btype,
            "total_bets": total,
            "wins":       wins,
            "losses":     losses,
            "pushes":     pushes,
            "win_rate":   round(wins / total * 100, 2) if total > 0 else 0,
            "units_wagered": round(wagered, 2),
            "profit_units":  round(profit, 4),
            "roi_pct":       round(profit / wagered * 100, 2) if wagered > 0 else 0,
            "avg_clv":       round(clv_avg, 4) if not pd.isna(clv_avg) else 0,
        })

    return pd.DataFrame(rows).sort_values("roi_pct", ascending=False)


def performance_by_month() -> pd.DataFrame:
    """Monthly P&L summary."""
    df = get_bet_history()
    if df.empty:
        return pd.DataFrame()

    settled = df[df["result"] != "PENDING"].copy()
    if settled.empty:
        return pd.DataFrame()

    settled["month"] = settled["bet_date"].str[:7]  # YYYY-MM
    rows = []
    for month, grp in settled.groupby("month"):
        wins    = (grp["result"] == "WIN").sum()
        total   = len(grp)
        wagered = grp["bet_units"].sum()
        profit  = grp["profit_units"].fillna(0).sum()
        rows.append({
            "month":     month,
            "bets":      total,
            "wins":      wins,
            "win_rate":  round(wins / total * 100, 2) if total > 0 else 0,
            "profit":    round(profit, 4),
            "roi_pct":   round(profit / wagered * 100, 2) if wagered > 0 else 0,
        })

    return pd.DataFrame(rows).sort_values("month")


def performance_by_team() -> pd.DataFrame:
    """ROI by team (from game join)."""
    session = get_session()
    try:
        bets  = session.query(Bet).join(Game).all()
        rows  = []
        for bet in bets:
            if bet.result == "PENDING":
                continue
            game = bet.game
            team = game.home_team if bet.bet_type in ("ML_HOME", "RL_HOME") else game.away_team
            rows.append({
                "team":    team,
                "result":  bet.result,
                "units":   bet.bet_units,
                "profit":  bet.profit_units or 0.0,
            })

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        summary = df.groupby("team").agg(
            bets=("result", "count"),
            wins=("result", lambda x: (x == "WIN").sum()),
            profit=("profit", "sum"),
            wagered=("units", "sum"),
        ).reset_index()
        summary["roi_pct"]   = (summary["profit"] / summary["wagered"] * 100).round(2)
        summary["win_rate"]  = (summary["wins"] / summary["bets"] * 100).round(2)
        return summary.sort_values("roi_pct", ascending=False)
    finally:
        session.close()


def _bet_to_dict(bet: Bet) -> dict:
    return {
        "id":                 bet.id,
        "game_id":            bet.game_id,
        "bet_date":           bet.bet_date,
        "bet_type":           bet.bet_type,
        "model_prob":         bet.model_prob,
        "market_odds_open":   bet.market_odds_open,
        "market_odds_bet":    bet.market_odds_bet,
        "market_odds_close":  bet.market_odds_close,
        "edge":               bet.edge,
        "kelly_fraction":     bet.kelly_fraction,
        "bet_units":          bet.bet_units,
        "result":             bet.result,
        "profit_units":       bet.profit_units,
        "clv":                bet.clv,
        "notes":              bet.notes,
        "created_at":         str(bet.created_at),
    }
