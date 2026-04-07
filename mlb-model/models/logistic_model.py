"""
Logistic regression models for ML/RL predictions.

Two separate models are maintained:
    - home_win: probability the home team wins (moneyline)
    - run_line_home: probability the home team covers the run line

Both use L2-regularized LogisticRegression, era-based sample weights,
and CalibratedClassifierCV (isotonic) for well-calibrated probabilities.
"""

from __future__ import annotations

import logging
import sys
import os
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import (
    MIN_PITCHER_IP,
    POST_RULE_CHANGE_SEASONS,
    RECENCY_WEIGHT_POST,
    RECENCY_WEIGHT_PRE,
    VIF_THRESHOLD,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Era-based sample weight helper
# ---------------------------------------------------------------------------

def get_sample_weight(
    df: pd.DataFrame,
    season_col: str = "season",
) -> np.ndarray:
    """
    Assign higher weight to post-rule-change seasons.

    Args:
        df: DataFrame containing a season column.
        season_col: Column name holding the season year (int).

    Returns:
        1-D numpy array of float weights, one per row.
    """
    weights = np.where(
        df[season_col].isin(POST_RULE_CHANGE_SEASONS),
        RECENCY_WEIGHT_POST,
        RECENCY_WEIGHT_PRE,
    ).astype(float)
    return weights


# ---------------------------------------------------------------------------
# Base logistic model
# ---------------------------------------------------------------------------

class _BaseLogisticModel:
    """
    Internal base: L2 logistic regression wrapped in a calibrated pipeline.

    Subclasses set ``model_type`` for logging purposes.
    """

    model_type: str = "base"

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1_000,
        cv_folds: int = 5,
        random_state: int = 42,
    ) -> None:
        self.C = C
        self.max_iter = max_iter
        self.cv_folds = cv_folds
        self.random_state = random_state

        self._pipeline: Optional[Pipeline] = None
        self._feature_cols: list[str] = []
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_pipeline(self) -> Pipeline:
        base_lr = LogisticRegression(
            penalty="l2",
            C=self.C,
            max_iter=self.max_iter,
            solver="lbfgs",
            random_state=self.random_state,
            n_jobs=-1,
        )
        calibrated = CalibratedClassifierCV(
            estimator=base_lr,
            method="isotonic",
            cv=self.cv_folds,
        )
        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", calibrated),
            ]
        )
        return pipeline

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "_BaseLogisticModel":
        """
        Fit the logistic model.

        Args:
            X: Feature DataFrame.  Rows with insufficient pitcher IP
               (``home_sp_ip`` or ``away_sp_ip`` < MIN_PITCHER_IP) are
               dropped before fitting.
            y: Binary target series (1 = home outcome, 0 = away outcome).
            sample_weight: Per-row weights.  If None, uniform weights are
                           used.  Shape must match X after IP gating.

        Returns:
            self

        Raises:
            ValueError: If fewer than 10 samples survive IP gating.
        """
        # ── Sample size gating ────────────────────────────────────────
        mask = pd.Series(True, index=X.index)
        for col in ("home_sp_ip", "away_sp_ip"):
            if col in X.columns:
                mask &= X[col] >= MIN_PITCHER_IP

        X_fit = X.loc[mask].reset_index(drop=True)
        y_fit = y.loc[mask].reset_index(drop=True)

        dropped = (~mask).sum()
        if dropped:
            logger.info(
                "[%s] IP gating dropped %d rows (MIN_PITCHER_IP=%d)",
                self.model_type, dropped, MIN_PITCHER_IP,
            )

        if len(X_fit) < 10:
            raise ValueError(
                f"[{self.model_type}] Only {len(X_fit)} samples after IP "
                f"gating (MIN_PITCHER_IP={MIN_PITCHER_IP}).  "
                "Cannot reliably fit logistic model."
            )

        if sample_weight is not None:
            sw_fit = sample_weight[mask.values]
        else:
            sw_fit = np.ones(len(X_fit))

        self._feature_cols = list(X_fit.columns)
        self._pipeline = self._build_pipeline()

        # CalibratedClassifierCV passes sample_weight via fit_params
        fit_params = {"clf__sample_weight": sw_fit}

        logger.info(
            "[%s] Fitting on %d samples, %d features",
            self.model_type, len(X_fit), len(self._feature_cols),
        )
        self._pipeline.fit(X_fit, y_fit, **fit_params)
        self._is_fitted = True
        logger.info("[%s] Fit complete.", self.model_type)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return calibrated probability estimates.

        Args:
            X: Feature DataFrame with the same columns used during fit.

        Returns:
            2-D array of shape (n_samples, 2): [:, 1] is P(home outcome).

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        self._check_fitted()
        X_val = X[self._feature_cols]
        return self._pipeline.predict_proba(X_val)

    def get_feature_importance(self) -> pd.Series:
        """
        Return absolute logistic regression coefficients as a ranked Series.

        The calibrated wrapper does not expose coefficients directly; we
        extract them from the underlying estimators and average across folds.

        Returns:
            pd.Series indexed by feature name, sorted descending.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        self._check_fitted()

        calibrated_clf = self._pipeline.named_steps["clf"]

        # Average coefficients across calibration folds
        coef_list = []
        for est in calibrated_clf.calibrated_classifiers_:
            lr = est.estimator
            if hasattr(lr, "coef_"):
                coef_list.append(lr.coef_[0])

        if not coef_list:
            logger.warning("[%s] No coefficients found.", self.model_type)
            return pd.Series(dtype=float)

        mean_coef = np.mean(coef_list, axis=0)
        importance = pd.Series(
            np.abs(mean_coef), index=self._feature_cols
        ).sort_values(ascending=False)
        return importance

    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._is_fitted or self._pipeline is None:
            raise RuntimeError(
                f"[{self.model_type}] Model has not been fitted yet. "
                "Call fit() first."
            )


# ---------------------------------------------------------------------------
# Specialised models
# ---------------------------------------------------------------------------

class HomeWinLogisticModel(_BaseLogisticModel):
    """Logistic model predicting P(home team wins)."""

    model_type = "home_win"

    def predict_home_win_prob(self, X: pd.DataFrame) -> np.ndarray:
        """
        Convenience wrapper returning P(home_win) as a 1-D array.

        Args:
            X: Feature DataFrame.

        Returns:
            1-D array of home-win probabilities.
        """
        return self.predict_proba(X)[:, 1]


class RunLineHomeLogisticModel(_BaseLogisticModel):
    """Logistic model predicting P(home team covers the run line, typically -1.5)."""

    model_type = "run_line_home"

    def predict_rl_cover_prob(self, X: pd.DataFrame) -> np.ndarray:
        """
        Convenience wrapper returning P(home covers RL) as a 1-D array.

        Args:
            X: Feature DataFrame.

        Returns:
            1-D array of run-line-cover probabilities.
        """
        return self.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_logistic_models(
    C: float = 1.0,
    max_iter: int = 1_000,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, _BaseLogisticModel]:
    """
    Instantiate all logistic models.

    Returns:
        Dict with keys 'home_win' and 'run_line_home'.
    """
    return {
        "home_win": HomeWinLogisticModel(
            C=C, max_iter=max_iter, cv_folds=cv_folds, random_state=random_state
        ),
        "run_line_home": RunLineHomeLogisticModel(
            C=C, max_iter=max_iter, cv_folds=cv_folds, random_state=random_state
        ),
    }
