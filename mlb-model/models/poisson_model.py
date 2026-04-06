"""
poisson_model.py — Poisson regression model for MLB run totals.
Most important model for over/under betting.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import poisson
import joblib

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.build_features import FEATURE_COLS

try:
    import statsmodels.api as sm
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Features most relevant to run-scoring
POISSON_FEATURES = [
    "home_pyth_win_pct", "away_pyth_win_pct",
    "home_sp_xfip_weighted", "away_sp_xfip_weighted",
    "home_bullpen_xfip", "away_bullpen_xfip",
    "home_wrc_plus_vs_hand", "away_wrc_plus_vs_hand",
    "home_team_iso", "away_team_iso",
    "temperature_f", "wind_speed_mph", "wind_out",
    "home_babip_luck", "away_babip_luck",
    "is_home_back_to_back", "is_away_back_to_back",
]


def _safe_float(val, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


class MLBPoissonModel:
    """
    Models each team's expected runs as independent Poisson processes.
    P(total > X) = 1 - sum of joint Poisson PMFs up to X.
    """

    def __init__(self):
        self.home_model  = None   # fitted statsmodels GLM
        self.away_model  = None
        self.home_params = None   # numpy coefficient array (fallback)
        self.away_params = None
        self.feature_cols = None
        self.home_mean   = 4.5    # league-average runs
        self.away_mean   = 4.3

    def _get_feature_cols(self, df: pd.DataFrame) -> list:
        return [c for c in POISSON_FEATURES if c in df.columns]

    def train(self, features_df: pd.DataFrame):
        """
        Fit two separate Poisson GLMs:
          home_score ~ POISSON_FEATURES
          away_score ~ POISSON_FEATURES
        """
        cols = self._get_feature_cols(features_df)
        self.feature_cols = cols

        df = features_df.dropna(subset=cols + ["home_score", "away_score"])
        X  = df[cols].values.astype(float)
        y_home = df["home_score"].values.astype(float)
        y_away = df["away_score"].values.astype(float)

        self.home_mean = float(np.mean(y_home))
        self.away_mean = float(np.mean(y_away))

        if HAS_STATSMODELS and len(df) > 50:
            X_sm = sm.add_constant(X)
            try:
                self.home_model = sm.GLM(
                    y_home, X_sm, family=sm.families.Poisson()
                ).fit(maxiter=100, disp=False)
                self.away_model = sm.GLM(
                    y_away, X_sm, family=sm.families.Poisson()
                ).fit(maxiter=100, disp=False)
                print(f"  PoissonModel — fitted GLM on {len(df)} games  "
                      f"home_mu={self.home_mean:.2f}  away_mu={self.away_mean:.2f}")
            except Exception as e:
                print(f"  PoissonModel GLM failed, using mean fallback: {e}")
                self.home_model = None
                self.away_model = None
        else:
            # Simple fallback: OLS on log-transformed runs
            from sklearn.linear_model import Ridge
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import make_pipeline
            self.home_model = make_pipeline(StandardScaler(), Ridge())
            self.away_model = make_pipeline(StandardScaler(), Ridge())
            self.home_model.fit(X, np.log1p(y_home))
            self.away_model.fit(X, np.log1p(y_away))
            self._sklearn_fallback = True
            print(f"  PoissonModel — sklearn fallback on {len(df)} games")

        return self

    def _predict_lambda(self, features_dict: dict) -> tuple:
        """Returns (lambda_home, lambda_away) expected runs."""
        if self.feature_cols is None:
            return self.home_mean, self.away_mean

        x = np.array([[_safe_float(features_dict.get(c, 0.0)) for c in self.feature_cols]])

        if self.home_model is None and self.away_model is None:
            return self.home_mean, self.away_mean

        if HAS_STATSMODELS and hasattr(self.home_model, "predict") and not hasattr(self, "_sklearn_fallback"):
            x_sm      = sm.add_constant(x, has_constant="add")
            try:
                lam_home = float(self.home_model.predict(x_sm)[0])
                lam_away = float(self.away_model.predict(x_sm)[0])
            except Exception:
                lam_home = self.home_mean
                lam_away = self.away_mean
        else:
            # sklearn ridge fallback
            lam_home = float(np.expm1(self.home_model.predict(x)[0]))
            lam_away = float(np.expm1(self.away_model.predict(x)[0]))

        # Clip to reasonable range
        lam_home = max(1.0, min(lam_home, 15.0))
        lam_away = max(1.0, min(lam_away, 15.0))
        return lam_home, lam_away

    def predict_run_distribution(self, features_dict: dict,
                                  max_runs: int = 20) -> np.ndarray:
        """
        Returns (max_runs+1) x (max_runs+1) matrix of
        P(home_runs=i, away_runs=j) for i, j in 0..max_runs.
        """
        lam_home, lam_away = self._predict_lambda(features_dict)

        home_pmf = np.array([poisson.pmf(i, lam_home) for i in range(max_runs + 1)])
        away_pmf = np.array([poisson.pmf(j, lam_away) for j in range(max_runs + 1)])

        # Outer product for joint distribution
        return np.outer(home_pmf, away_pmf)

    def predict_total_prob(self, features_dict: dict,
                            total_line: float) -> dict:
        """
        Returns P(over), P(under), P(push) for a given total line.
        """
        dist = self.predict_run_distribution(features_dict)
        n    = dist.shape[0]
        over_prob  = 0.0
        under_prob = 0.0
        push_prob  = 0.0

        for i in range(n):
            for j in range(n):
                total = i + j
                if total > total_line:
                    over_prob  += dist[i, j]
                elif total < total_line:
                    under_prob += dist[i, j]
                else:
                    push_prob  += dist[i, j]

        return {
            "over":  round(over_prob,  4),
            "under": round(under_prob, 4),
            "push":  round(push_prob,  4),
        }

    def predict_f5_prob(self, features_dict: dict, f5_line: float) -> dict:
        """
        F5 total probability using SP-only features (no bullpen).
        Approximation: scale expected runs by 0.55 for first 5 innings.
        """
        f5_features = features_dict.copy()
        # Scale down: starters typically pitch ~5 innings, ~55% of game runs
        scale = 0.55
        for k in ["home_pyth_win_pct", "away_pyth_win_pct",
                  "home_sp_xfip_weighted", "away_sp_xfip_weighted"]:
            if k in f5_features:
                pass  # keep as-is; lambdas are scaled below

        lam_home, lam_away = self._predict_lambda(f5_features)
        lam_home_f5 = lam_home * scale
        lam_away_f5 = lam_away * scale

        max_runs  = 15
        home_pmf  = np.array([poisson.pmf(i, lam_home_f5) for i in range(max_runs + 1)])
        away_pmf  = np.array([poisson.pmf(j, lam_away_f5) for j in range(max_runs + 1)])
        dist      = np.outer(home_pmf, away_pmf)

        over_prob  = 0.0
        under_prob = 0.0
        push_prob  = 0.0

        for i in range(max_runs + 1):
            for j in range(max_runs + 1):
                total = i + j
                if total > f5_line:
                    over_prob  += dist[i, j]
                elif total < f5_line:
                    under_prob += dist[i, j]
                else:
                    push_prob  += dist[i, j]

        return {
            "over":  round(over_prob,  4),
            "under": round(under_prob, 4),
            "push":  round(push_prob,  4),
        }

    def predict_moneyline_prob(self, features_dict: dict) -> dict:
        """
        P(home wins) = sum of P(home_runs=i > away_runs=j) over all i,j.
        Ties excluded (they go to extra innings — assign 50/50).
        """
        dist      = self.predict_run_distribution(features_dict)
        n         = dist.shape[0]
        home_win  = 0.0
        away_win  = 0.0
        tie_prob  = 0.0

        for i in range(n):
            for j in range(n):
                if i > j:
                    home_win += dist[i, j]
                elif i < j:
                    away_win += dist[i, j]
                else:
                    tie_prob += dist[i, j]

        # Allocate ties 50/50 (extra innings)
        home_total = home_win + tie_prob * 0.5
        away_total = away_win + tie_prob * 0.5

        return {
            "home": round(home_total, 4),
            "away": round(away_total, 4),
        }

    def predict_expected_runs(self, features_dict: dict) -> dict:
        """Returns expected (lambda) runs for each team."""
        lam_home, lam_away = self._predict_lambda(features_dict)
        return {
            "home_expected_runs": round(lam_home, 2),
            "away_expected_runs": round(lam_away, 2),
            "expected_total":     round(lam_home + lam_away, 2),
        }

    def save(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "poisson_model.pkl")
        joblib.dump({
            "home_model":   self.home_model,
            "away_model":   self.away_model,
            "feature_cols": self.feature_cols,
            "home_mean":    self.home_mean,
            "away_mean":    self.away_mean,
            "_sklearn_fallback": getattr(self, "_sklearn_fallback", False),
        }, path)
        print(f"  Saved Poisson model → {path}")

    def load(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "poisson_model.pkl")
        data = joblib.load(path)
        self.home_model   = data["home_model"]
        self.away_model   = data["away_model"]
        self.feature_cols = data["feature_cols"]
        self.home_mean    = data["home_mean"]
        self.away_mean    = data["away_mean"]
        if data.get("_sklearn_fallback"):
            self._sklearn_fallback = True
        return self
