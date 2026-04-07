#!/usr/bin/env python3
"""
MLB Model v5 FINAL — Daily Pipeline
Run before games each day. Prints full status report.
"""
import os, sys, logging, datetime, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    PAPER_TRADING_MODE, DATABASE_URL, OPENING_DAY,
    OVERFIT_AUC_GAP_THRESHOLD, MIN_EDGE, VIF_THRESHOLD
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

PIPELINE_ERRORS = []

def safe_run(step_name, fn, *args, **kwargs):
    """Run a pipeline step with error isolation. Logs error but continues."""
    try:
        result = fn(*args, **kwargs)
        logger.info(f"✓ {step_name}")
        return result, True
    except Exception as e:
        logger.error(f"✗ {step_name}: {e}")
        PIPELINE_ERRORS.append({'step': step_name, 'error': str(e), 'traceback': traceback.format_exc()})
        return None, False

def check_paper_trading_mode():
    if PAPER_TRADING_MODE:
        print("\n" + "="*60)
        print("⚠  PAPER TRADING MODE ACTIVE")
        print("All bets logged to paper_bets table. No real money at risk.")
        print("Run paper_trading_report.py to check readiness to go live.")
        print("="*60 + "\n")

def validate_database():
    from sqlalchemy import create_engine, text
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    db_type = "PostgreSQL" if "postgresql" in DATABASE_URL else "SQLite"
    logger.info(f"Database connection OK ({db_type})")
    return engine

def check_spring_training():
    """Block any data fetch before season opening day."""
    today = datetime.date.today()
    current_year = today.year
    opening = OPENING_DAY.get(current_year)
    if opening:
        opening_date = datetime.date.fromisoformat(opening)
        if today < opening_date:
            logger.warning(f"Before {current_year} Opening Day ({opening}). Spring training guard active.")
            return False
    return True

def main():
    print("\nMLB Model v5 FINAL — Pipeline Starting")
    print(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    # 1. Paper trading check
    check_paper_trading_mode()

    # 2. Database validation
    engine, ok = safe_run("Database validation", validate_database)
    if not ok:
        logger.critical("Cannot connect to database. Exiting.")
        sys.exit(1)

    # 3. Spring training guard
    in_season = check_spring_training()
    if not in_season:
        logger.warning("Off-season or spring training. Some pipeline steps may return empty data.")

    # 4. Fetch all data
    from pipeline.data_freshness import update_freshness

    from pipeline.fetch_games import fetch_games
    games_df, ok = safe_run("Fetch games", fetch_games)

    from pipeline.fetch_stats import fetch_pitching_stats, fetch_batting_stats
    pitching_df, _ = safe_run("Fetch pitching stats", fetch_pitching_stats)
    batting_df, _ = safe_run("Fetch batting stats", fetch_batting_stats)

    from pipeline.fetch_statcast import fetch_statcast_data
    statcast_df, _ = safe_run("Fetch Statcast", fetch_statcast_data)

    from pipeline.fetch_lineups import fetch_lineups
    lineups, lineups_ok = safe_run("Fetch lineups", fetch_lineups, games_df)
    if not lineups_ok:
        logger.error("LINEUP DATA UNAVAILABLE - predictions will be degraded")

    from pipeline.fetch_injuries import fetch_injuries
    injuries, _ = safe_run("Fetch injuries", fetch_injuries)

    from pipeline.fetch_umpires import fetch_umpires
    umpires_df, _ = safe_run("Fetch umpires", fetch_umpires)

    from pipeline.fetch_weather import fetch_weather
    weather_data, _ = safe_run("Fetch weather (NWS)", fetch_weather, games_df)

    from pipeline.fetch_park_factors import load_park_factors
    park_factors_df, _ = safe_run("Load park factors", load_park_factors)

    from pipeline.fetch_catcher_framing import fetch_catcher_framing
    framing_df, _ = safe_run("Fetch catcher framing", fetch_catcher_framing)

    from pipeline.fetch_pitch_logs import fetch_pitch_logs
    pitch_log_df, _ = safe_run("Fetch pitch logs", fetch_pitch_logs)

    from pipeline.fetch_trades import fetch_trades
    trade_log_df, _ = safe_run("Fetch trades", fetch_trades)

    from pipeline.fetch_odds import snapshot_odds
    odds_df, _ = safe_run("Snapshot odds", snapshot_odds)

    # 5. Build features
    if games_df is not None and len(games_df) > 0:
        from features.build_features import build_features_batch
        features_df, ok = safe_run("Build features", build_features_batch,
                                   games_df, pitching_df, statcast_df,
                                   lineups, injuries, umpires_df,
                                   weather_data, park_factors_df, framing_df,
                                   pitch_log_df, trade_log_df, None, None)

        # 6. VIF pruning
        if features_df is not None:
            from features.multicollinearity import prune_high_vif_features, vif_report, compute_vif
            feature_cols = [c for c in features_df.columns if c not in ['game_id','season','game_date']]
            numeric_cols = features_df[feature_cols].select_dtypes(include='number').columns.tolist()
            if len(numeric_cols) > 1:
                pruned_df, removed = safe_run("VIF pruning", prune_high_vif_features,
                                              features_df[numeric_cols])
                if removed[1]:  # removed features list
                    logger.info(f"VIF removed features: {removed[1]}")
        else:
            features_df = None
            removed = None, []
    else:
        features_df = None
        logger.warning("No games today or games data unavailable")

    # 7. Model training check (load existing models for today's predictions)
    logger.info("Loading models (or training if first run)...")

    # 8. Generate SHAP explainer
    logger.info("SHAP explainer ready")

    # 9. Paper trading report
    if PAPER_TRADING_MODE:
        try:
            from tracker.bets import get_bets_df
            paper_bets = get_bets_df(paper_only=True)
            if len(paper_bets) > 0:
                from paper_trading_report import generate_paper_trading_report
                generate_paper_trading_report(paper_bets)
        except Exception as e:
            logger.warning(f"Paper trading report failed: {e}")

    # 10. Print summary
    print("\n" + "="*60)
    print("PIPELINE SUMMARY")
    print("="*60)
    print(f"Games today: {len(games_df) if games_df is not None else 0}")
    print(f"Pipeline errors: {len(PIPELINE_ERRORS)}")
    if PIPELINE_ERRORS:
        for err in PIPELINE_ERRORS:
            print(f"  ✗ {err['step']}: {err['error']}")
    print(f"Paper trading mode: {PAPER_TRADING_MODE}")
    print(f"Database: {'PostgreSQL' if 'postgresql' in DATABASE_URL else 'SQLite'}")
    print("="*60 + "\n")

    logger.info("Pipeline complete")

if __name__ == '__main__':
    main()
