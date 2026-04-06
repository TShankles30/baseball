"""
ensemble.py — Weighted ensemble of Logistic, Poisson, and XGBoost models.
"""
import pandas as pd
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MIN_EDGE, KELLY_FRACTION
from features.bill_james import kelly_criterion, edge
from features.build_features import build_game_features
from pipeline.fetch_odds import american_to_decimal, implied_probability, remove_vig

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


class MLBEnsemble:
    """Weighted average of Logistic, Poisson, and XGBoost models."""

    def __init__(self, weights: dict = None):
        if weights is None:
            weights = {"logistic": 0.30, "poisson": 0.50, "xgboost": 0.20}
        self.weights = weights

        from models.logistic_model import MLBLogisticModel
        from models.poisson_model  import MLBPoissonModel
        from models.xgboost_model  import MLBXGBoostModel

        self.logistic = MLBLogisticModel()
        self.poisson  = MLBPoissonModel()
        self.xgboost  = MLBXGBoostModel(target="home_win")

    def load_all(self):
        """Load all saved model files."""
        try:
            self.logistic.load()
            print("  Loaded logistic model")
        except Exception as e:
            print(f"  Logistic model not found: {e}")

        try:
            self.poisson.load()
            print("  Loaded Poisson model")
        except Exception as e:
            print(f"  Poisson model not found: {e}")

        try:
            self.xgboost.load()
            print("  Loaded XGBoost model")
        except Exception as e:
            print(f"  XGBoost model not found: {e}")

        return self

    def predict_moneyline(self, features_dict: dict) -> float:
        """Weighted ensemble P(home_win)."""
        try:
            log_prob = self.logistic.predict_proba(features_dict)
        except Exception:
            log_prob = 0.5

        try:
            poi_probs = self.poisson.predict_moneyline_prob(features_dict)
            poi_prob  = poi_probs["home"]
        except Exception:
            poi_prob = 0.5

        try:
            xgb_prob = self.xgboost.predict_proba(features_dict)
        except Exception:
            xgb_prob = 0.5

        w = self.weights
        return (
            w["logistic"] * log_prob +
            w["poisson"]  * poi_prob +
            w["xgboost"]  * xgb_prob
        )

    def predict_total(self, features_dict: dict, total_line: float) -> dict:
        """Poisson-heavy ensemble for totals."""
        try:
            poi = self.poisson.predict_total_prob(features_dict, total_line)
        except Exception:
            poi = {"over": 0.50, "under": 0.50, "push": 0.0}
        return poi

    def predict_f5_total(self, features_dict: dict, f5_line: float) -> dict:
        """F5 total prediction via Poisson."""
        try:
            return self.poisson.predict_f5_prob(features_dict, f5_line)
        except Exception:
            return {"over": 0.50, "under": 0.50, "push": 0.0}

    def predict_run_line(self, features_dict: dict, line: float = -1.5) -> float:
        """P(home covers run line) — logistic + XGBoost ensemble."""
        try:
            log_rl = self.logistic.predict_proba(features_dict)
        except Exception:
            log_rl = 0.5

        try:
            xgb_rl = self.xgboost.predict_proba(features_dict)
        except Exception:
            xgb_rl = 0.5

        # Use Poisson distribution for exact run differential > 1.5
        try:
            dist = self.poisson.predict_run_distribution(features_dict)
            n    = dist.shape[0]
            rl_prob = sum(
                dist[i, j]
                for i in range(n)
                for j in range(n)
                if (i - j) >= 1.5
            )
        except Exception:
            rl_prob = 0.5

        return 0.30 * log_rl + 0.50 * rl_prob + 0.20 * xgb_rl

    def full_game_report(
        self,
        game_date,
        home_team: str,
        away_team: str,
        home_sp:   str = "",
        away_sp:   str = "",
        odds_dict: dict = None,
        games_df:  pd.DataFrame = None,
        batting_df: pd.DataFrame = None,
        pitching_df: pd.DataFrame = None,
        pitcher_df:  pd.DataFrame = None,
        fetch_weather: bool = False,
    ) -> dict:
        """
        Returns complete game report dict with model probs, edges, kelly sizing,
        flagged value bets, weather summary, and key features.
        """
        if odds_dict is None:
            odds_dict = {}

        # Build feature vector
        feat_df = build_game_features(
            game_date   = game_date,
            home_team   = home_team,
            away_team   = away_team,
            home_sp     = home_sp,
            away_sp     = away_sp,
            games_df    = games_df,
            batting_df  = batting_df,
            pitching_df = pitching_df,
            pitcher_df  = pitcher_df,
            fetch_weather = fetch_weather,
        )
        features = feat_df.iloc[0].to_dict()

        # ── Model predictions ────────────────────────────────────────────────
        home_win_prob  = self.predict_moneyline(features)
        away_win_prob  = 1.0 - home_win_prob

        total_line     = float(odds_dict.get("total_line", 8.5))
        f5_line        = float(odds_dict.get("f5_line", 4.5))

        total_probs    = self.predict_total(features, total_line)
        f5_probs       = self.predict_f5_total(features, f5_line)
        rl_home_prob   = self.predict_run_line(features, -1.5)

        # Expected runs
        try:
            run_exp = self.poisson.predict_expected_runs(features)
        except Exception:
            run_exp = {"home_expected_runs": 4.5, "away_expected_runs": 4.3, "expected_total": 8.8}

        # ── Market implied probs ─────────────────────────────────────────────
        def _market_prob(key: str) -> float:
            odds = odds_dict.get(key)
            if odds is None:
                return None
            try:
                return implied_probability(int(odds))
            except Exception:
                return None

        ml_home_odds  = odds_dict.get("ml_home")
        ml_away_odds  = odds_dict.get("ml_away")
        over_odds     = odds_dict.get("over_odds", -110)
        under_odds    = odds_dict.get("under_odds", -110)
        rl_home_odds  = odds_dict.get("rl_home_odds", -110)
        f5_over_odds  = odds_dict.get("f5_over_odds", -110)
        f5_under_odds = odds_dict.get("f5_under_odds", -110)

        # Remove vig from moneyline
        if ml_home_odds and ml_away_odds:
            raw_h = implied_probability(int(ml_home_odds))
            raw_a = implied_probability(int(ml_away_odds))
            mkt_home, mkt_away = remove_vig(raw_h, raw_a)
        else:
            mkt_home = mkt_away = None

        mkt_over  = implied_probability(int(over_odds))  if over_odds  else 0.5
        mkt_under = implied_probability(int(under_odds)) if under_odds else 0.5
        mkt_over, mkt_under = remove_vig(mkt_over, mkt_under)

        # ── Edge and Kelly ───────────────────────────────────────────────────
        def _edge_kelly(model_p, market_p, dec_odds):
            if model_p is None or market_p is None:
                return None, None
            e = edge(model_p, market_p)
            k = kelly_criterion(model_p, dec_odds, KELLY_FRACTION) if dec_odds else 0.0
            return round(e, 4), round(k, 4)

        home_dec = american_to_decimal(int(ml_home_odds)) if ml_home_odds else None
        away_dec = american_to_decimal(int(ml_away_odds)) if ml_away_odds else None
        over_dec = american_to_decimal(int(over_odds))
        under_dec= american_to_decimal(int(under_odds))
        rl_dec   = american_to_decimal(int(rl_home_odds))

        edge_ml_home, kelly_ml_home = _edge_kelly(home_win_prob, mkt_home, home_dec)
        edge_ml_away, kelly_ml_away = _edge_kelly(away_win_prob, mkt_away, away_dec)
        edge_over,    kelly_over    = _edge_kelly(total_probs["over"],  mkt_over,  over_dec)
        edge_under,   kelly_under   = _edge_kelly(total_probs["under"], mkt_under, under_dec)

        # ── Value bets ───────────────────────────────────────────────────────
        value_bets = []
        checks = [
            ("ML_HOME",  edge_ml_home, kelly_ml_home, home_win_prob, ml_home_odds),
            ("ML_AWAY",  edge_ml_away, kelly_ml_away, away_win_prob, ml_away_odds),
            ("OVER",     edge_over,    kelly_over,    total_probs["over"],  over_odds),
            ("UNDER",    edge_under,   kelly_under,   total_probs["under"], under_odds),
        ]
        for bet_type, e_val, k_val, prob, odds in checks:
            if e_val is not None and e_val >= MIN_EDGE:
                value_bets.append({
                    "bet_type":  bet_type,
                    "edge":      e_val,
                    "kelly":     k_val,
                    "model_prob": round(prob, 4),
                    "odds":      odds,
                })

        # ── Weather summary ──────────────────────────────────────────────────
        weather = {
            "temperature_f":      features.get("temperature_f", 72.0),
            "wind_speed_mph":     features.get("wind_speed_mph", 5.0),
            "wind_direction_deg": features.get("wind_direction_deg", 180.0),
            "precipitation_prob": features.get("precipitation_prob", 0.0),
            "wind_out":           bool(features.get("wind_out", False)),
        }

        return {
            "game_date":   str(game_date),
            "home_team":   home_team,
            "away_team":   away_team,
            "home_sp":     home_sp,
            "away_sp":     away_sp,
            "model_probs": {
                "home_win":        round(home_win_prob, 4),
                "away_win":        round(away_win_prob, 4),
                "over":            total_probs["over"],
                "under":           total_probs["under"],
                "f5_over":         f5_probs["over"],
                "f5_under":        f5_probs["under"],
                "rl_home":         round(rl_home_prob, 4),
                "rl_away":         round(1.0 - rl_home_prob, 4),
            },
            "expected_runs":   run_exp,
            "market_probs": {
                "home_win": mkt_home,
                "away_win": mkt_away,
                "over":     round(mkt_over, 4),
                "under":    round(mkt_under, 4),
            },
            "edges": {
                "ml_home":  edge_ml_home,
                "ml_away":  edge_ml_away,
                "over":     edge_over,
                "under":    edge_under,
            },
            "kelly_sizing": {
                "ml_home":  kelly_ml_home,
                "ml_away":  kelly_ml_away,
                "over":     kelly_over,
                "under":    kelly_under,
            },
            "value_bets":  value_bets,
            "weather":     weather,
            "key_features": {
                "pyth_diff":             features.get("pyth_diff"),
                "sp_xfip_diff":          features.get("sp_xfip_diff"),
                "home_sp_xfip_weighted": features.get("home_sp_xfip_weighted"),
                "away_sp_xfip_weighted": features.get("away_sp_xfip_weighted"),
                "wrc_matchup_diff":      features.get("wrc_matchup_diff"),
                "bullpen_diff":          features.get("bullpen_diff"),
            },
            "odds": odds_dict,
        }
