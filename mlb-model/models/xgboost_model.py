"""
xgboost_model.py — XGBoost gradient boosting model for MLB predictions.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import joblib

from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.build_features import FEATURE_COLS

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class MLBXGBoostModel:
    def __init__(self, target: str = "home_win"):
        self.target       = target
        self.model        = None
        self.feature_cols = None
        self._importances = None

    def _prepare(self, features_df: pd.DataFrame):
        cols  = [c for c in FEATURE_COLS if c in features_df.columns]
        self.feature_cols = cols
        df    = features_df.dropna(subset=cols + [self.target])
        X     = df[cols].values.astype(float)
        y     = df[self.target].values.astype(int)
        return X, y

    def train(self, features_df: pd.DataFrame):
        """
        Hyperparameter search using TimeSeriesSplit, then final fit.
        """
        X, y = self._prepare(features_df)

        if not HAS_XGB:
            # Fallback to RandomForest if XGBoost unavailable
            from sklearn.ensemble import RandomForestClassifier
            self.model = RandomForestClassifier(n_estimators=200, random_state=42)
            self.model.fit(X, y)
            self._importances = pd.DataFrame({
                "feature":    self.feature_cols,
                "importance": self.model.feature_importances_,
            }).sort_values("importance", ascending=False).reset_index(drop=True)
            print(f"  XGBoostModel (RF fallback) [{self.target}] — fitted {len(y)} samples")
            return self

        param_grid = {
            "n_estimators":     [100, 200, 300],
            "max_depth":        [3, 4, 5, 6],
            "learning_rate":    [0.01, 0.05, 0.10, 0.15],
            "subsample":        [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "min_child_weight": [1, 3, 5],
        }

        tscv = TimeSeriesSplit(n_splits=5)
        base = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )

        n_iter = min(20, len(features_df) // 50) if len(features_df) > 50 else 5
        search = RandomizedSearchCV(
            base,
            param_grid,
            n_iter=n_iter,
            cv=tscv,
            scoring="roc_auc",
            random_state=42,
            refit=True,
            n_jobs=-1,
        )

        search.fit(X, y)
        self.model = search.best_estimator_

        train_preds = self.model.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, train_preds)
        print(f"  XGBoostModel [{self.target}] — best CV AUC: {search.best_score_:.4f}  "
              f"train AUC: {auc:.4f}  best params: {search.best_params_}")

        self._importances = pd.DataFrame({
            "feature":    self.feature_cols,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        return self

    def predict_proba(self, features_dict: dict) -> float:
        """Returns P(home_win) or P(target=1)."""
        if self.model is None or self.feature_cols is None:
            return 0.5
        x = np.array([[float(features_dict.get(c, 0.0)) for c in self.feature_cols]])
        return float(self.model.predict_proba(x)[0, 1])

    def feature_importance_df(self) -> pd.DataFrame:
        """Returns sorted DataFrame of feature names and importances."""
        if self._importances is None:
            return pd.DataFrame(columns=["feature", "importance"])
        return self._importances.copy()

    def save(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / f"xgboost_{self.target}_model.pkl")
        joblib.dump({
            "model":        self.model,
            "feature_cols": self.feature_cols,
            "target":       self.target,
            "importances":  self._importances,
        }, path)
        print(f"  Saved XGBoost model [{self.target}] → {path}")

    def load(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / f"xgboost_{self.target}_model.pkl")
        data = joblib.load(path)
        self.model        = data["model"]
        self.feature_cols = data["feature_cols"]
        self.target       = data["target"]
        self._importances = data.get("importances")
        return self
