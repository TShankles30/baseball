"""
models/ensemble.py
Weighted ensemble combining logistic regression, XGBoost, and Poisson models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MIN_EDGE, WIDE_CONFIDENCE_THRESHOLD, KELLY_FRACTION, MAX_BET_UNITS


class MLBEnsemble:
    """
    Weighted ensemble of logistic, XGBoost, and Poisson models for MLB game prediction.

    Outputs full prediction dictionary covering: moneyline probabilities, totals,
    first-five-innings props, team totals, confidence intervals, SHAP explanations,
    and value bets.
    """

    def __init__(
        self,
        logistic_model: Any,
        xgb_model: Any,
        poisson_model: Any,
        shap_explainer: Any,
        weights: dict | None = None,
    ) -> None:
        """
        Parameters
        ----------
        logistic_model  : fitted logistic regression model with .predict_proba(X)
        xgb_model       : fitted XGBoost model with .predict_proba(X)
        poisson_model   : fitted Poisson model with .predict_lambda(X)
        shap_explainer  : MLBSHAPExplainer instance
        weights         : dict with keys 'logistic', 'xgb' (must sum to 1.0)
        """
        self.logistic_model = logistic_model
        self.xgb_model = xgb_model
        self.poisson_model = poisson_model
        self.shap_explainer = shap_explainer

        if weights is None:
            weights = {"logistic": 0.35, "xgb": 0.65}

        total = sum(weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Ensemble weights must sum to 1.0, got {total}. Weights: {weights}"
            )
        self.weights = weights

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, features_dict: dict) -> dict:
        """
        Generate a full prediction for a single game.

        Parameters
        ----------
        features_dict : dict  All features for this game.

        Returns
        -------
        dict with keys:
            home_win_prob, away_win_prob
            total_lambda, over_prob, under_prob
            f5_home_prob, f5_away_prob, f5_over_prob
            team_total_home, team_total_away
            confidence_interval (lower, upper)
            wide_ci_flag
            shap_explanation
            value_bets
        """
        X = self._features_to_array(features_dict)

        # ── Moneyline probabilities ──────────────────────────────────────────
        logistic_home = self._safe_predict_proba(self.logistic_model, X, class_idx=1)
        xgb_home = self._safe_predict_proba(self.xgb_model, X, class_idx=1)

        home_win_prob = (
            self.weights["logistic"] * logistic_home
            + self.weights["xgb"] * xgb_home
        )
        home_win_prob = float(np.clip(home_win_prob, 0.01, 0.99))
        away_win_prob = 1.0 - home_win_prob

        # ── Poisson / totals ─────────────────────────────────────────────────
        total_lambda = self._safe_predict_lambda(features_dict)
        over_prob, under_prob = self._total_probs(total_lambda, features_dict)

        # ── First-five-innings ───────────────────────────────────────────────
        f5_home_prob, f5_away_prob, f5_over_prob = self._f5_probs(
            features_dict, home_win_prob, total_lambda
        )

        # ── Team totals ───────────────────────────────────────────────────────
        home_run_share = features_dict.get("home_run_share", 0.52)
        away_run_share = 1.0 - float(home_run_share)
        team_total_home = total_lambda * float(home_run_share)
        team_total_away = total_lambda * away_run_share

        # ── Confidence interval ───────────────────────────────────────────────
        ci_widening_factor = float(features_dict.get("ci_widening_factor", 1.0))
        lower, upper = self._compute_ci(home_win_prob, ci_widening_factor)

        wide_ci = bool((upper - lower) > WIDE_CONFIDENCE_THRESHOLD)

        # ── SHAP explanation ─────────────────────────────────────────────────
        shap_explanation = None
        if self.shap_explainer is not None:
            try:
                shap_explanation = self.shap_explainer.explain_prediction(features_dict)
            except Exception:
                shap_explanation = None

        prediction = {
            "home_win_prob": round(home_win_prob, 4),
            "away_win_prob": round(away_win_prob, 4),
            "total_lambda": round(total_lambda, 3),
            "over_prob": round(over_prob, 4),
            "under_prob": round(under_prob, 4),
            "f5_home_prob": round(f5_home_prob, 4),
            "f5_away_prob": round(f5_away_prob, 4),
            "f5_over_prob": round(f5_over_prob, 4),
            "team_total_home": round(team_total_home, 3),
            "team_total_away": round(team_total_away, 3),
            "confidence_interval": (round(lower, 4), round(upper, 4)),
            "wide_ci_flag": wide_ci,
            "shap_explanation": shap_explanation,
            "value_bets": [],  # populated by get_value_bets() after odds are known
        }
        return prediction

    def get_value_bets(self, prediction_dict: dict, odds_dict: dict) -> list[dict]:
        """
        Compare model probabilities to market odds and identify value bets.

        Parameters
        ----------
        prediction_dict : dict  Output of predict()
        odds_dict       : dict  Keys: 'home_ml', 'away_ml', 'total_line',
                                'over_odds', 'under_odds',
                                'f5_home_odds', 'f5_away_odds', 'f5_over_odds',
                                'f5_under_odds' (all American odds)

        Returns
        -------
        list of dicts, each with:
            bet_type, edge, model_prob, market_prob,
            recommended_units, kelly_fraction, odds
        """
        value_bets: list[dict] = []

        checks = [
            ("home_ml", prediction_dict["home_win_prob"], odds_dict.get("home_ml")),
            ("away_ml", prediction_dict["away_win_prob"], odds_dict.get("away_ml")),
            ("over", prediction_dict["over_prob"], odds_dict.get("over_odds")),
            ("under", prediction_dict["under_prob"], odds_dict.get("under_odds")),
            ("f5_home", prediction_dict["f5_home_prob"], odds_dict.get("f5_home_odds")),
            ("f5_away", prediction_dict["f5_away_prob"], odds_dict.get("f5_away_odds")),
            ("f5_over", prediction_dict["f5_over_prob"], odds_dict.get("f5_over_odds")),
        ]

        for bet_type, model_prob, american_odds in checks:
            if american_odds is None:
                continue
            edge, market_prob = self._compute_edge(model_prob, american_odds)
            if edge < MIN_EDGE:
                continue

            kelly = self._kelly_fraction(model_prob, american_odds)
            recommended_units = round(
                min(kelly * KELLY_FRACTION, MAX_BET_UNITS), 2
            )

            value_bets.append(
                {
                    "bet_type": bet_type,
                    "edge": round(edge, 4),
                    "model_prob": round(model_prob, 4),
                    "market_prob": round(market_prob, 4),
                    "recommended_units": recommended_units,
                    "kelly_fraction": round(kelly, 4),
                    "odds": american_odds,
                }
            )

        # Sort by edge descending
        value_bets.sort(key=lambda x: x["edge"], reverse=True)
        return value_bets

    def _compute_ci(
        self, base_prob: float, ci_widening_factor: float = 1.0
    ) -> tuple[float, float]:
        """
        Compute a bootstrap-style confidence interval for base_prob.

        Uses a normal approximation: the standard deviation of a Bernoulli
        random variable with probability p is sqrt(p*(1-p)).  We then apply
        a 1.96 sigma band (95% CI) and scale by ci_widening_factor.

        Parameters
        ----------
        base_prob          : float  The predicted win probability
        ci_widening_factor : float  Multiplier to widen CI (e.g. 1.3 for uncertainty)

        Returns
        -------
        (lower_95, upper_95) tuple of floats
        """
        sigma = np.sqrt(base_prob * (1.0 - base_prob))
        half_width = 1.96 * sigma * ci_widening_factor
        lower = float(np.clip(base_prob - half_width, 0.01, 0.99))
        upper = float(np.clip(base_prob + half_width, 0.01, 0.99))
        return lower, upper

    # ── Private helpers ────────────────────────────────────────────────────────

    def _features_to_array(self, features_dict: dict) -> np.ndarray:
        """
        Convert features_dict to a 2D numpy array for sklearn-style models.
        Preserves insertion order as of Python 3.7+.
        """
        values = []
        for v in features_dict.values():
            try:
                values.append(float(v))
            except (TypeError, ValueError):
                values.append(0.0)
        return np.array(values, dtype=np.float64).reshape(1, -1)

    def _safe_predict_proba(self, model: Any, X: np.ndarray, class_idx: int = 1) -> float:
        """Call model.predict_proba safely; return 0.5 on failure."""
        try:
            proba = model.predict_proba(X)
            return float(proba[0, class_idx])
        except Exception:
            return 0.5

    def _safe_predict_lambda(self, features_dict: dict) -> float:
        """Call poisson_model.predict_lambda safely; return 8.5 on failure."""
        try:
            return float(self.poisson_model.predict_lambda(features_dict))
        except Exception:
            try:
                X = self._features_to_array(features_dict)
                return float(self.poisson_model.predict(X)[0])
            except Exception:
                return 8.5  # league-average total

    def _total_probs(
        self, total_lambda: float, features_dict: dict
    ) -> tuple[float, float]:
        """Compute over/under probabilities from Poisson lambda."""
        from scipy.stats import poisson as scipy_poisson

        total_line = float(features_dict.get("total_line", 8.5))

        if total_line != int(total_line):
            threshold = int(np.floor(total_line))
        else:
            threshold = int(total_line)

        under_prob = float(scipy_poisson.cdf(threshold, total_lambda))
        over_prob = 1.0 - under_prob
        over_prob = float(np.clip(over_prob, 0.01, 0.99))
        under_prob = float(np.clip(under_prob, 0.01, 0.99))
        return over_prob, under_prob

    def _f5_probs(
        self,
        features_dict: dict,
        full_game_home_prob: float,
        total_lambda: float,
    ) -> tuple[float, float, float]:
        """
        Estimate first-five-inning probabilities.

        Simple approximation:
        - F5 win probs regress toward 50% because SP quality dominates but
          less total variance → closer to coin flip than full game.
        - F5 lambda ≈ 55% of full-game lambda (roughly 5/9 innings).
        """
        regression_factor = float(features_dict.get("f5_regression_factor", 0.70))
        f5_home_prob = 0.50 + (full_game_home_prob - 0.50) * regression_factor
        f5_home_prob = float(np.clip(f5_home_prob, 0.15, 0.85))
        f5_away_prob = 1.0 - f5_home_prob

        f5_lambda_fraction = float(features_dict.get("f5_lambda_fraction", 0.55))
        f5_lambda = total_lambda * f5_lambda_fraction
        f5_total_line = float(features_dict.get("f5_total_line", f5_lambda))

        from scipy.stats import poisson as scipy_poisson

        if f5_total_line != int(f5_total_line):
            threshold = int(np.floor(f5_total_line))
        else:
            threshold = int(f5_total_line)

        f5_under = float(scipy_poisson.cdf(threshold, f5_lambda))
        f5_over_prob = float(np.clip(1.0 - f5_under, 0.01, 0.99))

        return f5_home_prob, f5_away_prob, f5_over_prob

    @staticmethod
    def _compute_edge(model_prob: float, american_odds: float) -> tuple[float, float]:
        """Return (edge, market_prob) for a given side."""
        if american_odds >= 100:
            market_prob = 100.0 / (american_odds + 100.0)
        else:
            market_prob = abs(american_odds) / (abs(american_odds) + 100.0)
        return float(model_prob - market_prob), float(market_prob)

    @staticmethod
    def _kelly_fraction(prob: float, american_odds: float) -> float:
        """Full Kelly fraction for this bet."""
        if american_odds >= 100:
            b = american_odds / 100.0
        else:
            b = 100.0 / abs(american_odds)
        kelly = (prob * (b + 1.0) - 1.0) / b
        return float(max(kelly, 0.0))
