import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sqlalchemy import create_engine, Column, Integer, Float, String, Boolean, DateTime, Text, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from sqlalchemy import event
from datetime import datetime
import json
from config import DATABASE_URL

Base = declarative_base()
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(bind=engine)

class Bet(Base):
    __tablename__ = 'bets'
    id = Column(Integer, primary_key=True)
    game_id = Column(String(50), nullable=False)
    bet_date = Column(DateTime, default=datetime.utcnow)
    bet_type = Column(String(20), nullable=False)  # ml_home, ml_away, over, under, f5_home, etc.
    team = Column(String(50))
    odds = Column(Integer, nullable=False)  # American odds
    juice = Column(Float)
    units = Column(Float, nullable=False)
    result = Column(String(10))  # WIN, LOSS, PUSH, pending
    clv = Column(Float)  # Closing Line Value
    benchmark_book = Column(String(30))
    benchmark_rank = Column(Integer)
    is_paper = Column(Boolean, default=True)
    model_prob = Column(Float)
    edge = Column(Float)
    timing_bucket = Column(String(20))  # e.g. "24h", "8h"
    settled_at = Column(DateTime)
    closing_odds = Column(Integer)
    home_team = Column(String(50))
    away_team = Column(String(50))
    book = Column(String(30))
    notes = Column(Text)

class PaperBet(Base):
    __tablename__ = 'paper_bets'
    id = Column(Integer, primary_key=True)
    game_id = Column(String(50), nullable=False)
    bet_date = Column(DateTime, default=datetime.utcnow)
    bet_type = Column(String(20), nullable=False)
    team = Column(String(50))
    odds = Column(Integer, nullable=False)
    juice = Column(Float)
    units = Column(Float, nullable=False)
    result = Column(String(10))
    clv = Column(Float)
    benchmark_book = Column(String(30))
    is_paper = Column(Boolean, default=True)
    model_prob = Column(Float)
    edge = Column(Float)
    timing_bucket = Column(String(20))
    settled_at = Column(DateTime)
    closing_odds = Column(Integer)
    home_team = Column(String(50))
    away_team = Column(String(50))
    book = Column(String(30))

class OpeningLineAlert(Base):
    __tablename__ = 'opening_line_alerts'
    id = Column(Integer, primary_key=True)
    game_id = Column(String(50), nullable=False)
    bet_type = Column(String(20))
    book = Column(String(30))
    opening_odds = Column(Integer)
    model_prob = Column(Float)
    juice_adjusted_edge = Column(Float)
    alert_timestamp = Column(DateTime, default=datetime.utcnow)
    acted_on = Column(Boolean, default=False)
    resulting_bet_id = Column(Integer, nullable=True)
    closing_odds = Column(Integer, nullable=True)
    clv_if_acted = Column(Float, nullable=True)
    home_team = Column(String(50))
    away_team = Column(String(50))
    urgency = Column(String(10))  # high, medium
    expires_at = Column(DateTime, nullable=True)

class BankrollProjection(Base):
    __tablename__ = 'bankroll_projections'
    id = Column(Integer, primary_key=True)
    run_date = Column(DateTime, default=datetime.utcnow)
    starting_bankroll = Column(Float)
    win_rate_assumed = Column(Float)
    avg_edge_assumed = Column(Float)
    p50_final = Column(Float)
    p10_final = Column(Float)
    p90_final = Column(Float)
    prob_double = Column(Float)
    prob_ruin = Column(Float)
    n_weeks = Column(Integer)
    interpretation = Column(Text)

class DataFreshnessLog(Base):
    __tablename__ = 'data_freshness'
    id = Column(Integer, primary_key=True)
    source_name = Column(String(50), nullable=False)
    last_updated = Column(DateTime)
    age_hours_at_prediction = Column(Float, nullable=True)
    is_stale = Column(Boolean)
    game_id = Column(String(50), nullable=True)

class ModelHealth(Base):
    __tablename__ = 'model_health'
    id = Column(Integer, primary_key=True)
    model_type = Column(String(30))
    version = Column(String(50))
    train_auc = Column(Float)
    cv_auc = Column(Float)
    overfit_gap = Column(Float)
    run_date = Column(DateTime, default=datetime.utcnow)
    group_attribution_json = Column(Text)

class GroupAttributionHistory(Base):
    __tablename__ = 'group_attribution_history'
    id = Column(Integer, primary_key=True)
    model_version = Column(String(50))
    run_date = Column(DateTime, default=datetime.utcnow)
    group_name = Column(String(50))
    shap_pct = Column(Float)

class BeatReporterLog(Base):
    __tablename__ = 'beat_reporter_log'
    id = Column(Integer, primary_key=True)
    game_date = Column(DateTime)
    team = Column(String(10))
    reporter = Column(String(100))
    scratch_reported_at = Column(DateTime, nullable=True)
    official_feed_updated_at = Column(DateTime, nullable=True)
    lead_time_minutes = Column(Float, nullable=True)

class TaxLedger(Base):
    __tablename__ = 'tax_ledger'
    id = Column(Integer, primary_key=True)
    bet_id = Column(Integer, nullable=False)
    entry_type = Column(String(10), nullable=False)  # 'win' or 'loss'
    gross_amount = Column(Float, nullable=False)
    year = Column(Integer, nullable=False)
    logged_at = Column(DateTime, default=datetime.utcnow)

class BookStatusLog(Base):
    __tablename__ = 'book_status_log'
    id = Column(Integer, primary_key=True)
    book = Column(String(30), nullable=False)
    status = Column(String(20), nullable=False)  # active, limited, closed
    notes = Column(Text)
    logged_at = Column(DateTime, default=datetime.utcnow)

class WithdrawalLog(Base):
    __tablename__ = 'withdrawal_log'
    id = Column(Integer, primary_key=True)
    book = Column(String(30), nullable=False)
    amount_dollars = Column(Float, nullable=False)
    request_date = Column(DateTime, nullable=False)
    status = Column(String(20), nullable=False)  # pending, completed, rejected
    completed_date = Column(DateTime, nullable=True)
    days_to_complete = Column(Float, nullable=True)

class EVLog(Base):
    __tablename__ = 'ev_log'
    id = Column(Integer, primary_key=True)
    bet_id = Column(Integer, nullable=False)
    model_edge = Column(Float)
    market_edge = Column(Float)
    ev_gap = Column(Float)
    logged_at = Column(DateTime, default=datetime.utcnow)

class RetrainLog(Base):
    __tablename__ = 'retrain_log'
    id = Column(Integer, primary_key=True)
    trigger_reason = Column(Text)
    scheduled_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    status = Column(String(20), default='scheduled')

def create_all_tables():
    Base.metadata.create_all(engine)

def get_session():
    return SessionLocal()

def get_all_table_names():
    return [t.name for t in Base.metadata.sorted_tables]

create_all_tables()
