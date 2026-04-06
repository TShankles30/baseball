"""
db.py — SQLAlchemy + SQLite database layer for bet tracker.
"""
import os
from datetime import datetime
from pathlib import Path

from sqlalchemy import (
    create_engine, Column, Integer, Float, String, DateTime,
    ForeignKey, Enum, Boolean, Text, event
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
import enum

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATABASE_PATH

BASE_DIR = Path(__file__).resolve().parents[1]
DB_URL   = f"sqlite:///{BASE_DIR / DATABASE_PATH}"

engine  = create_engine(DB_URL, connect_args={"check_same_thread": False})
Session = sessionmaker(bind=engine)
Base    = declarative_base()


class BetType(enum.Enum):
    ML_HOME  = "ML_HOME"
    ML_AWAY  = "ML_AWAY"
    OVER     = "OVER"
    UNDER    = "UNDER"
    F5_OVER  = "F5_OVER"
    F5_UNDER = "F5_UNDER"
    RL_HOME  = "RL_HOME"
    RL_AWAY  = "RL_AWAY"


class BetResult(enum.Enum):
    WIN     = "WIN"
    LOSS    = "LOSS"
    PUSH    = "PUSH"
    PENDING = "PENDING"


class Game(Base):
    __tablename__ = "games"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    game_date       = Column(String(20), nullable=False)
    home_team       = Column(String(10), nullable=False)
    away_team       = Column(String(10), nullable=False)
    home_sp         = Column(String(100), default="")
    away_sp         = Column(String(100), default="")
    home_score      = Column(Integer)
    away_score      = Column(Integer)
    total_runs      = Column(Float)
    f5_home_score   = Column(Integer)
    f5_away_score   = Column(Integer)
    weather_temp    = Column(Float)
    weather_wind_speed  = Column(Float)
    weather_wind_dir    = Column(Float)
    weather_precip      = Column(Float)
    created_at      = Column(DateTime, default=datetime.utcnow)

    predictions = relationship("ModelPrediction", back_populates="game")
    bets        = relationship("Bet", back_populates="game")


class ModelPrediction(Base):
    __tablename__ = "model_predictions"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    game_id         = Column(Integer, ForeignKey("games.id"), nullable=False)
    model_version   = Column(String(50), default="1.0")
    home_win_prob   = Column(Float)
    away_win_prob   = Column(Float)
    over_prob       = Column(Float)
    under_prob      = Column(Float)
    total_line      = Column(Float)
    f5_over_prob    = Column(Float)
    f5_under_prob   = Column(Float)
    f5_line         = Column(Float)
    home_rl_prob    = Column(Float)
    away_rl_prob    = Column(Float)
    run_line        = Column(Float, default=-1.5)
    created_at      = Column(DateTime, default=datetime.utcnow)

    game = relationship("Game", back_populates="predictions")


class Bet(Base):
    __tablename__ = "bets"

    id                  = Column(Integer, primary_key=True, autoincrement=True)
    game_id             = Column(Integer, ForeignKey("games.id"), nullable=False)
    bet_date            = Column(String(20), nullable=False)
    bet_type            = Column(String(20), nullable=False)
    model_prob          = Column(Float)
    market_odds_open    = Column(Integer)
    market_odds_bet     = Column(Integer, nullable=False)
    market_odds_close   = Column(Integer)
    edge                = Column(Float)
    kelly_fraction      = Column(Float)
    bet_units           = Column(Float, default=1.0)
    result              = Column(String(10), default="PENDING")
    profit_units        = Column(Float)
    clv                 = Column(Float)
    notes               = Column(Text, default="")
    created_at          = Column(DateTime, default=datetime.utcnow)

    game = relationship("Game", back_populates="bets")


class Bankroll(Base):
    __tablename__ = "bankroll"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    date            = Column(String(20), nullable=False)
    starting_units  = Column(Float, default=100.0)
    current_units   = Column(Float, default=100.0)
    total_bets      = Column(Integer, default=0)
    wins            = Column(Integer, default=0)
    losses          = Column(Integer, default=0)
    pushes          = Column(Integer, default=0)
    roi_pct         = Column(Float, default=0.0)
    win_rate        = Column(Float, default=0.0)
    avg_clv         = Column(Float, default=0.0)


def init_db():
    """Create all tables."""
    Base.metadata.create_all(engine)
    print(f"  Database initialized at {BASE_DIR / DATABASE_PATH}")


def get_session():
    """Return a new SQLAlchemy session."""
    return Session()


def upsert_game(session, game_data: dict) -> Game:
    """Insert or update a game record. Matches on game_date + home_team + away_team."""
    existing = session.query(Game).filter_by(
        game_date = game_data.get("game_date"),
        home_team = game_data.get("home_team"),
        away_team = game_data.get("away_team"),
    ).first()

    if existing:
        for k, v in game_data.items():
            if hasattr(existing, k):
                setattr(existing, k, v)
        game = existing
    else:
        game = Game(**{k: v for k, v in game_data.items() if hasattr(Game, k)})
        session.add(game)

    session.flush()
    return game


def insert_prediction(session, pred_data: dict) -> ModelPrediction:
    """Insert a model prediction row."""
    pred = ModelPrediction(**{k: v for k, v in pred_data.items() if hasattr(ModelPrediction, k)})
    session.add(pred)
    session.flush()
    return pred


def insert_bet(session, bet_data: dict) -> Bet:
    """Insert a new bet record."""
    bet = Bet(**{k: v for k, v in bet_data.items() if hasattr(Bet, k)})
    session.add(bet)
    session.flush()
    return bet


def update_bet_result(session, bet_id: int, result: str,
                       closing_odds: int = None, profit: float = None) -> Bet:
    """Update a bet with final result, CLV, and profit."""
    bet = session.query(Bet).filter_by(id=bet_id).first()
    if not bet:
        raise ValueError(f"Bet {bet_id} not found")

    bet.result = result

    if closing_odds is not None:
        bet.market_odds_close = closing_odds
        from features.bill_james import clv as calc_clv
        try:
            bet.clv = calc_clv(bet.market_odds_bet, closing_odds)
        except Exception:
            bet.clv = 0.0

    if profit is not None:
        bet.profit_units = profit
    elif result == "WIN":
        from pipeline.fetch_odds import american_to_decimal
        dec   = american_to_decimal(bet.market_odds_bet)
        bet.profit_units = round((dec - 1.0) * bet.bet_units, 4)
    elif result == "LOSS":
        bet.profit_units = -bet.bet_units
    elif result == "PUSH":
        bet.profit_units = 0.0

    session.flush()
    return bet


def get_bankroll_summary(session) -> dict:
    """Compute bankroll summary from settled bets."""
    from sqlalchemy import func

    all_bets    = session.query(Bet).all()
    settled     = [b for b in all_bets if b.result != "PENDING"]
    wins        = sum(1 for b in settled if b.result == "WIN")
    losses      = sum(1 for b in settled if b.result == "LOSS")
    pushes      = sum(1 for b in settled if b.result == "PUSH")
    total_wagered = sum(b.bet_units for b in settled)
    total_profit  = sum(b.profit_units or 0.0 for b in settled)
    clv_vals      = [b.clv for b in settled if b.clv is not None]

    roi = (total_profit / total_wagered * 100) if total_wagered > 0 else 0.0
    win_rate = (wins / len(settled) * 100) if settled else 0.0

    return {
        "total_bets":    len(all_bets),
        "settled_bets":  len(settled),
        "pending_bets":  len(all_bets) - len(settled),
        "wins":          wins,
        "losses":        losses,
        "pushes":        pushes,
        "win_rate_pct":  round(win_rate, 2),
        "total_wagered": round(total_wagered, 2),
        "total_profit":  round(total_profit, 4),
        "roi_pct":       round(roi, 2),
        "avg_clv":       round(sum(clv_vals) / len(clv_vals), 4) if clv_vals else 0.0,
    }


if __name__ == "__main__":
    init_db()
