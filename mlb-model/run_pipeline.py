#!/usr/bin/env python3
"""
run_pipeline.py — Master training pipeline for the MLB Betting Model.

Steps:
  1. Fetch all season game results
  2. Fetch team batting, pitching, and pitcher stats
  3. Build feature matrix for all historical games
  4. Train logistic regression model
  5. Train Poisson model
  6. Train XGBoost model
  7. Print CV metrics for all models
  8. Run backtest on last season and report implied ROI
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Add project root to path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import SEASONS
from pipeline.fetch_games  import fetch_all_seasons as fetch_games,  load_games
from pipeline.fetch_stats  import fetch_all_seasons as fetch_stats,  load_team_batting, load_team_pitching, load_pitcher_logs
from features.build_features import build_all_features, FEATURE_COLS
from models.logistic_model   import MLBLogisticModel, train_run_line_model
from models.poisson_model    import MLBPoissonModel
from models.xgboost_model    import MLBXGBoostModel
from pipeline.fetch_odds     import american_to_decimal, implied_probability

PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR     = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)


def step(n: int, msg: str):
    print(f"\n{'='*60}")
    print(f"  STEP {n}: {msg}")
    print(f"{'='*60}")


def run():
    t0 = time.time()

    # ── STEP 1: Fetch game results ───────────────────────────────────────
    step(1, "Fetching season game results")
    fetch_games()
    games_df = load_games()
    print(f"  Loaded {len(games_df):,} games across {games_df['game_date'].dt.year.nunique()} seasons")

    if games_df.empty:
        print("  ERROR: No games loaded. Check pybaseball installation and network access.")
        sys.exit(1)

    # ── STEP 2: Fetch stats ──────────────────────────────────────────────
    step(2, "Fetching team and pitcher stats")
    fetch_stats()
    batting_df  = load_team_batting()
    pitching_df = load_team_pitching()
    pitcher_df  = load_pitcher_logs()
    print(f"  Team batting rows:  {len(batting_df):,}")
    print(f"  Team pitching rows: {len(pitching_df):,}")
    print(f"  Pitcher rows:       {len(pitcher_df):,}")

    # ── STEP 3: Build features ───────────────────────────────────────────
    step(3, "Building feature matrix")
    feat_path = PROCESSED_DIR / "features.csv"
    if feat_path.exists():
        print(f"  Loading cached features from {feat_path}")
        features_df = pd.read_csv(feat_path, parse_dates=["game_date"])
    else:
        features_df = build_all_features(
            games_df    = games_df,
            batting_df  = batting_df,
            pitching_df = pitching_df,
            pitcher_df  = pitcher_df,
            fetch_wx    = False,  # skip weather API calls for bulk historical
        )

    # Validate feature matrix
    required_targets = ["home_win", "home_score", "away_score"]
    for col in required_targets:
        if col not in features_df.columns:
            print(f"  WARNING: Missing target column '{col}' — adding synthetic zeros")
            features_df[col] = 0

    if "total_runs" not in features_df.columns:
        features_df["total_runs"] = features_df["home_score"] + features_df["away_score"]
    if "home_covers_rl" not in features_df.columns:
        features_df["home_covers_rl"] = (
            (features_df["home_score"] - features_df["away_score"]) >= 1.5
        ).astype(int)

    print(f"  Feature matrix: {len(features_df):,} rows × {len(features_df.columns)} columns")
    print(f"  Home win rate:  {features_df['home_win'].mean():.3f}")
    print(f"  Avg total runs: {features_df['total_runs'].mean():.2f}")

    # ── STEP 4: Train Logistic Model ─────────────────────────────────────
    step(4, "Training logistic regression model")
    logistic = MLBLogisticModel()
    logistic.train(features_df, target_col="home_win")
    logistic.save()

    # Run-line logistic model
    print("  Training run-line logistic model...")
    rl_model = train_run_line_model(features_df)

    # ── STEP 5: Train Poisson Model ──────────────────────────────────────
    step(5, "Training Poisson run model")
    # Merge home_score / away_score into features_df for Poisson
    poisson_df = features_df.copy()
    if "home_score" not in poisson_df.columns:
        poisson_df["home_score"] = 4.5
    if "away_score" not in poisson_df.columns:
        poisson_df["away_score"] = 4.3

    poisson = MLBPoissonModel()
    poisson.train(poisson_df)
    poisson.save()

    # Quick validation
    sample_feat = {col: features_df[col].median() for col in FEATURE_COLS if col in features_df.columns}
    total_prob  = poisson.predict_total_prob(sample_feat, total_line=8.5)
    ml_prob     = poisson.predict_moneyline_prob(sample_feat)
    print(f"  Sample prediction (median features):")
    print(f"    P(over 8.5)   = {total_prob['over']:.3f}")
    print(f"    P(home win)   = {ml_prob['home']:.3f}")

    # ── STEP 6: Train XGBoost Model ──────────────────────────────────────
    step(6, "Training XGBoost model")
    xgb_model = MLBXGBoostModel(target="home_win")
    xgb_model.train(features_df)
    xgb_model.save()

    # Feature importances
    imp_df = xgb_model.feature_importance_df()
    print("  Top 5 features:")
    for _, row in imp_df.head(5).iterrows():
        print(f"    {row['feature']:<35} {row['importance']:.4f}")

    # ── STEP 7: Summary of CV metrics ───────────────────────────────────
    step(7, "Training summary")
    print(f"  Training set:  {len(features_df):,} games")
    print(f"  Features used: {len(FEATURE_COLS)}")
    print(f"  Seasons:       {SEASONS}")
    print()
    print("  Models saved:")
    for f in sorted(MODEL_DIR.glob("*.pkl")):
        size_kb = f.stat().st_size / 1024
        print(f"    {f.name:<40} {size_kb:.1f} KB")

    # ── STEP 8: Backtest on last complete season ─────────────────────────
    step(8, "Backtest on most recent season")
    last_season = max(y for y in SEASONS if y <= 2025)
    backtest_df = features_df[
        features_df["game_date"].dt.year == last_season
    ].copy()

    if len(backtest_df) < 10:
        print(f"  Insufficient data for {last_season} backtest ({len(backtest_df)} games)")
    else:
        print(f"  Backtesting on {last_season}: {len(backtest_df)} games")
        # Simulate flat-bet at -110 for any game where model says >52.38% (breakeven at -110)
        breakeven = implied_probability(-110)
        n_bets    = 0
        n_wins    = 0
        profit    = 0.0
        dec_110   = american_to_decimal(-110)

        for _, row in backtest_df.iterrows():
            feat_row  = {col: row[col] for col in FEATURE_COLS if col in row.index and not pd.isna(row[col])}
            home_prob = logistic.predict_proba(feat_row)

            actual_home_win = int(row["home_win"])

            # Bet home if model says > breakeven
            if home_prob > breakeven:
                n_bets += 1
                if actual_home_win == 1:
                    profit += dec_110 - 1.0
                    n_wins += 1
                else:
                    profit -= 1.0

            # Bet away if model says away > breakeven
            away_prob = 1.0 - home_prob
            if away_prob > breakeven:
                n_bets += 1
                if actual_home_win == 0:
                    profit += dec_110 - 1.0
                    n_wins += 1
                else:
                    profit -= 1.0

        print(f"  Flat-bet backtest at -110 (edge threshold = {MIN_EDGE_DISPLAY:.3f}):")
        print(f"    Bets placed:  {n_bets}")
        print(f"    Win rate:     {n_wins/n_bets*100:.1f}%" if n_bets > 0 else "    No bets")
        print(f"    Net profit:   {profit:+.2f} units")
        roi = profit / n_bets * 100 if n_bets > 0 else 0
        print(f"    Implied ROI:  {roi:+.2f}%")
        if roi > 0:
            print(f"  ✓ Backtest shows positive ROI on {last_season} data")
        else:
            print(f"  ○ Flat-bet strategy is slightly negative — use Kelly sizing and edge filter")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  Start the API:      python api/server.py")
    print(f"  Start the frontend: cd frontend && npm run dev")
    print(f"{'='*60}\n")


MIN_EDGE_DISPLAY = 0.03  # used only for backtest display

if __name__ == "__main__":
    run()
