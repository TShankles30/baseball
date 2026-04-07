import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

from config import PAPER_TRADING_MODE, TIMING_BUCKETS_HOURS
from tracker.db import get_session, Bet, PaperBet
from tracker.clv import compute_clv, get_benchmark_odds


def _compute_timing_bucket(game_start_dt: Optional[datetime] = None) -> str:
    """
    Determine timing bucket (hours before game) based on current time vs game start.
    If game_start_dt is None, defaults to '999h' (open-ended).
    Buckets are defined by TIMING_BUCKETS_HOURS = [0.5, 1, 2, 4, 8, 12, 24, 48, 999].
    """
    if game_start_dt is None:
        return '999h'

    now = datetime.utcnow()
    # Strip tz if present
    if hasattr(game_start_dt, 'tzinfo') and game_start_dt.tzinfo is not None:
        game_start_dt = game_start_dt.replace(tzinfo=None)

    delta_hours = (game_start_dt - now).total_seconds() / 3600.0
    if delta_hours < 0:
        return '0h'  # already started / past

    for threshold in sorted(TIMING_BUCKETS_HOURS):
        if delta_hours <= threshold:
            if threshold == int(threshold):
                return f'{int(threshold)}h'
            return f'{threshold}h'

    return '999h'


def log_bet(
    game_id: str,
    bet_type: str,
    team: str,
    odds: int,
    units: float,
    model_prob: float,
    edge: float,
    book: Optional[str] = None,
    home_team: Optional[str] = None,
    away_team: Optional[str] = None,
    is_paper: Optional[bool] = None,
    game_start_dt: Optional[datetime] = None,
    notes: Optional[str] = None,
) -> int:
    """
    Log a bet to either the Bet or PaperBet table.
    is_paper defaults to the global PAPER_TRADING_MODE if not specified.
    Returns the saved bet's id.
    """
    use_paper = is_paper if is_paper is not None else PAPER_TRADING_MODE

    # Compute juice from American odds
    if odds > 0:
        dec = (odds / 100.0) + 1.0
    else:
        dec = (100.0 / abs(odds)) + 1.0
    juice = round(1.0 / dec, 6)

    timing_bucket = _compute_timing_bucket(game_start_dt)

    session = get_session()
    try:
        if use_paper:
            record = PaperBet(
                game_id=game_id,
                bet_date=datetime.utcnow(),
                bet_type=bet_type,
                team=team,
                odds=int(odds),
                juice=juice,
                units=float(units),
                result='pending',
                is_paper=True,
                model_prob=float(model_prob),
                edge=float(edge),
                timing_bucket=timing_bucket,
                home_team=home_team,
                away_team=away_team,
                book=book,
            )
        else:
            record = Bet(
                game_id=game_id,
                bet_date=datetime.utcnow(),
                bet_type=bet_type,
                team=team,
                odds=int(odds),
                juice=juice,
                units=float(units),
                result='pending',
                is_paper=False,
                model_prob=float(model_prob),
                edge=float(edge),
                timing_bucket=timing_bucket,
                home_team=home_team,
                away_team=away_team,
                book=book,
                notes=notes,
            )

        session.add(record)
        session.commit()
        session.refresh(record)
        return record.id
    finally:
        session.close()


def get_open_bets(paper: Optional[bool] = None) -> List[Dict[str, Any]]:
    """
    Return unsettled bets (result='pending') as a list of dicts.
    paper=True -> PaperBet only, paper=False -> Bet only, paper=None -> both.
    """
    session = get_session()
    results = []
    try:
        if paper is None or paper is True:
            rows = session.query(PaperBet).filter(PaperBet.result == 'pending').all()
            for r in rows:
                results.append(_paper_bet_to_dict(r))
        if paper is None or paper is False:
            rows = session.query(Bet).filter(Bet.result == 'pending').all()
            for r in rows:
                results.append(_bet_to_dict(r))
    finally:
        session.close()
    return results


def settle_bet(
    bet_id: int,
    result: str,
    closing_odds: int,
    benchmark_book: Optional[str] = None,
    is_paper: bool = False,
    odds_snapshot_df: Optional[pd.DataFrame] = None,
) -> bool:
    """
    Settle a bet by updating result, CLV, benchmark info, and settled_at.
    result should be 'WIN', 'LOSS', or 'PUSH'.
    Returns True if the record was found and updated, False otherwise.
    """
    session = get_session()
    try:
        ModelClass = PaperBet if is_paper else Bet
        record = session.query(ModelClass).filter(ModelClass.id == bet_id).first()
        if record is None:
            return False

        record.result = result.upper()
        record.closing_odds = int(closing_odds)
        record.settled_at = datetime.utcnow()

        # Compute CLV
        clv_val = compute_clv(record.odds, closing_odds)
        record.clv = clv_val

        # Benchmark info
        if odds_snapshot_df is not None and not odds_snapshot_df.empty:
            bench_odds, bench_book, bench_rank = get_benchmark_odds(
                record.game_id, record.bet_type, odds_snapshot_df
            )
            if bench_book:
                record.benchmark_book = bench_book
                if hasattr(record, 'benchmark_rank'):
                    record.benchmark_rank = bench_rank
        elif benchmark_book:
            record.benchmark_book = benchmark_book

        session.commit()
        return True
    finally:
        session.close()


def get_bets_df(
    paper_only: bool = False,
    live_only: bool = False,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
) -> pd.DataFrame:
    """
    Return bets as a pandas DataFrame.
    paper_only: only PaperBet records.
    live_only: only Bet records.
    start_date / end_date: filter by bet_date.
    """
    session = get_session()
    try:
        frames = []

        if not live_only:
            q = session.query(PaperBet)
            if start_date:
                q = q.filter(PaperBet.bet_date >= start_date)
            if end_date:
                q = q.filter(PaperBet.bet_date <= end_date)
            paper_rows = q.all()
            if paper_rows:
                frames.append(pd.DataFrame([_paper_bet_to_dict(r) for r in paper_rows]))

        if not paper_only:
            q = session.query(Bet)
            if start_date:
                q = q.filter(Bet.bet_date >= start_date)
            if end_date:
                q = q.filter(Bet.bet_date <= end_date)
            live_rows = q.all()
            if live_rows:
                frames.append(pd.DataFrame([_bet_to_dict(r) for r in live_rows]))

        if not frames:
            return pd.DataFrame()

        df = pd.concat(frames, ignore_index=True)

        # Coerce types
        for col in ['odds', 'closing_odds', 'benchmark_rank']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        for col in ['units', 'clv', 'model_prob', 'edge', 'juice']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        for col in ['bet_date', 'settled_at']:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')

        return df
    finally:
        session.close()


def _bet_to_dict(r: Bet) -> dict:
    return {
        'id': r.id,
        'game_id': r.game_id,
        'bet_date': r.bet_date,
        'bet_type': r.bet_type,
        'team': r.team,
        'odds': r.odds,
        'juice': r.juice,
        'units': r.units,
        'result': r.result,
        'clv': r.clv,
        'benchmark_book': r.benchmark_book,
        'benchmark_rank': r.benchmark_rank,
        'is_paper': r.is_paper,
        'model_prob': r.model_prob,
        'edge': r.edge,
        'timing_bucket': r.timing_bucket,
        'settled_at': r.settled_at,
        'closing_odds': r.closing_odds,
        'home_team': r.home_team,
        'away_team': r.away_team,
        'book': r.book,
        'notes': r.notes,
        'source': 'live',
    }


def _paper_bet_to_dict(r: PaperBet) -> dict:
    return {
        'id': r.id,
        'game_id': r.game_id,
        'bet_date': r.bet_date,
        'bet_type': r.bet_type,
        'team': r.team,
        'odds': r.odds,
        'juice': r.juice,
        'units': r.units,
        'result': r.result,
        'clv': r.clv,
        'benchmark_book': r.benchmark_book,
        'benchmark_rank': None,
        'is_paper': r.is_paper,
        'model_prob': r.model_prob,
        'edge': r.edge,
        'timing_bucket': r.timing_bucket,
        'settled_at': r.settled_at,
        'closing_odds': r.closing_odds,
        'home_team': r.home_team,
        'away_team': r.away_team,
        'book': r.book,
        'notes': None,
        'source': 'paper',
    }
