"""
logistic_model.py — Logistic regression model for MLB win probability.
"""
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import brier_score_loss, roc_auc_score
import joblib

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.build_features import FEATURE_COLS

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class MLBLogisticModel:
    def __init__(self):
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LogisticRegression(C=1.0, max_iter=1000)),
        ])
        self.feature_cols = None

    def _prepare(self, features_df: pd.DataFrame, target_col: str):
        """Extract X, y arrays from DataFrame, dropping rows with NaN."""
        cols = [c for c in FEATURE_COLS if c in features_df.columns]
        self.feature_cols = cols
        df = features_df.dropna(subset=cols + [target_col])
        X  = df[cols].values.astype(float)
        y  = df[target_col].values.astype(int)
        return X, y

    def train(self, features_df: pd.DataFrame, target_col: str = "home_win"):
        """Train with TimeSeriesSplit CV, print AUC and Brier scores."""
        X, y = self._prepare(features_df, target_col)

        tscv   = TimeSeriesSplit(n_splits=5)
        aucs   = cross_val_score(self.pipeline, X, y, cv=tscv, scoring="roc_auc")
        briers = []
        for train_idx, val_idx in tscv.split(X):
            self.pipeline.fit(X[train_idx], y[train_idx])
            probs  = self.pipeline.predict_proba(X[val_idx])[:, 1]
            briers.append(brier_score_loss(y[val_idx], probs))

        print(f"  LogisticModel [{target_col}] — AUC: {aucs.mean():.4f} ± {aucs.std():.4f}  "
              f"Brier: {np.mean(briers):.4f}")

        # Final fit on all data
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, features_dict: dict) -> float:
        """Returns P(home_win) for a single game."""
        if self.feature_cols is None:
            raise RuntimeError("Model not trained. Call train() first.")
        row = pd.DataFrame([features_dict])
        X   = np.array([[row.get(c, [0.0])[0] if isinstance(row.get(c, [0.0]), list)
                         else float(row[c].iloc[0]) if c in row.columns else 0.0
                         for c in self.feature_cols]])
        return float(self.pipeline.predict_proba(X)[0, 1])

    def save(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "logistic_model.pkl")
        joblib.dump((self.pipeline, self.feature_cols), path)
        print(f"  Saved logistic model → {path}")

    def load(self, path: str = None):
        if path is None:
            path = str(MODEL_DIR / "logistic_model.pkl")
        self.pipeline, self.feature_cols = joblib.load(path)
        return self


def train_run_line_model(features_df: pd.DataFrame) -> "MLBLogisticModel":
    """Train a logistic model predicting if home team covers -1.5 run line."""
    model = MLBLogisticModel()
    model.pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LogisticRegression(C=0.5, max_iter=1000)),
    ])
    model.train(features_df, target_col="home_covers_rl")
    model.save(str(MODEL_DIR / "logistic_rl_model.pkl"))
    return model
