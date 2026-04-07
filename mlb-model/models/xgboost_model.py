"""
XGBoost ensemble model for MLB win/cover probability prediction.

Key features:
    - Early stopping via eval_set to prevent overfit on training data.
    - Overfit gating: if train_AUC - cv_AUC > OVERFIT_AUC_GAP_THRESHOLD,
      the model refuses to save and raises ValueError.
    - CalibratedClassifierCV (sigmoid) wraps the final XGBoost estimator
      for well-calibrated output probabilities.
    - feature_cols stored for downstream SHAP compatibility.
    - Model artifacts saved with ISO-timestamp versioning.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import (
    OVERFIT_AUC_GAP_THRESHOLD,
    MIN_PITCHER_IP,
    POST_RULE_CHANGE_SEASONS,
    RECENCY_WEIGHT_POST,
    RECENCY_WEIGHT_PRE,
)

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_XGB_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=10,
    gamma=1.0,
    reg_alpha=0.1,
    reg_lambda=1.0,
    use_label_encoder=False,
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)

_DEFAULT_EARLY_STOPPING_ROUNDS = 50
_DEFAULT_CV_FOLDS = 5


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class XGBoostMLBModel:
    """
    XGBoost classifier for MLB game outcomes with overfit gating.

    Usage::

        model = XGBoostMLBModel(model_type="home_win")
        model.fit(X_train, y_train, sample_weight=sw, eval_set=[(X_val, y_val)])
        probs = model.predict_proba(X_test)
        fi = model.get_feature_importance()
    """

    def __init__(
        self,
        model_type: str = "home_win",
        xgb_params: Optional[dict] = None,
        early_stopping_rounds: int = _DEFAULT_EARLY_STOPPING_ROUNDS,
        cv_folds: int = _DEFAULT_CV_FOLDS,
    ) -> None:
        self.model_type = model_type
        self.xgb_params = {**_DEFAULT_XGB_PARAMS, **(xgb_params or {})}
        self.early_stopping_rounds = early_stopping_rounds
        self.cv_folds = cv_folds

        self._xgb: Optional[XGBClassifier] = None
        self._calibrated: Optional[CalibratedClassifierCV] = None
        self._feature_cols: list[str] = []
        self._is_fitted: bool = False
        self.train_auc: float = 0.0
        self.cv_auc: float = 0.0
        self.model_version: str = ""

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[list[tuple[pd.DataFrame, pd.Series]]] = None,
    ) -> "XGBoostMLBModel":
        """
        Fit the XGBoost model with overfit gating.

        Steps:
            1. Apply IP gating (drop rows where SP IP < MIN_PITCHER_IP).
            2. Fit XGBoost with early stopping on eval_set (if provided).
            3. Compute cross-validated AUC.
            4. Compare train AUC vs CV AUC; raise if gap exceeds threshold.
            5. Wrap in CalibratedClassifierCV (sigmoid) for calibrated probs.

        Args:
            X: Feature DataFrame.
            y: Binary target (1 = home outcome).
            sample_weight: Per-row weights.
            eval_set: List of (X_val, y_val) tuples for early stopping.

        Returns:
            self

        Raises:
            ValueError: If fewer than 10 samples survive gating OR if
                        train_AUC - cv_AUC > OVERFIT_AUC_GAP_THRESHOLD.
        """
        # ── IP gating ─────────────────────────────────────────────────
        mask = pd.Series(True, index=X.index)
        for col in ("home_sp_ip", "away_sp_ip"):
            if col in X.columns:
                mask &= X[col] >= MIN_PITCHER_IP

        X_fit = X.loc[mask].reset_index(drop=True)
        y_fit = y.loc[mask].reset_index(drop=True)

        if (~mask).sum():
            logger.info(
                "[%s] IP gating dropped %d rows", self.model_type, (~mask).sum()
            )

        if len(X_fit) < 10:
            raise ValueError(
                f"[{self.model_type}] Only {len(X_fit)} samples after gating."
            )

        sw_fit = sample_weight[mask.values] if sample_weight is not None else None
        self._feature_cols = list(X_fit.columns)

        # ── XGBoost base fit ──────────────────────────────────────────
        self._xgb = XGBClassifier(**self.xgb_params)

        fit_kwargs: dict = {}
        if sw_fit is not None:
            fit_kwargs["sample_weight"] = sw_fit
        if eval_set:
            prepared_eval = [
                (ev_x[self._feature_cols], ev_y)
                for ev_x, ev_y in eval_set
            ]
            fit_kwargs["eval_set"] = prepared_eval
            fit_kwargs["verbose"] = False
            # early_stopping_rounds must be set on the estimator before fit
            self._xgb.set_params(early_stopping_rounds=self.early_stopping_rounds)

        logger.info(
            "[%s] Fitting XGBoost on %d samples, %d features",
            self.model_type, len(X_fit), len(self._feature_cols),
        )
        self._xgb.fit(X_fit, y_fit, **fit_kwargs)

        # ── Train AUC ─────────────────────────────────────────────────
        from sklearn.metrics import roc_auc_score
        train_preds = self._xgb.predict_proba(X_fit)[:, 1]
        self.train_auc = float(roc_auc_score(y_fit, train_preds))

        # ── CV AUC ───────────────────────────────────────────────────
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        xgb_cv = XGBClassifier(**{**self.xgb_params, "early_stopping_rounds": None})
        cv_scores = cross_val_score(
            xgb_cv, X_fit, y_fit,
            cv=cv, scoring="roc_auc",
            fit_params={"sample_weight": sw_fit} if sw_fit is not None else {},
            n_jobs=-1,
        )
        self.cv_auc = float(np.mean(cv_scores))
        gap = self.train_auc - self.cv_auc

        logger.info(
            "[%s] train_AUC=%.4f cv_AUC=%.4f gap=%.4f threshold=%.4f",
            self.model_type, self.train_auc, self.cv_auc, gap,
            OVERFIT_AUC_GAP_THRESHOLD,
        )

        # ── Overfit gating ────────────────────────────────────────────
        if gap > OVERFIT_AUC_GAP_THRESHOLD:
            raise ValueError(
                f"[{self.model_type}] Overfit detected: "
                f"train_AUC={self.train_auc:.4f}, cv_AUC={self.cv_auc:.4f}, "
                f"gap={gap:.4f} > threshold={OVERFIT_AUC_GAP_THRESHOLD}. "
                "Model will NOT be saved. Tune regularisation or reduce features."
            )

        # ── Calibration ───────────────────────────────────────────────
        logger.info("[%s] Wrapping in CalibratedClassifierCV...", self.model_type)
        # Re-instantiate a clean estimator for calibration (no early stopping)
        xgb_for_cal = XGBClassifier(**{
            **self.xgb_params,
            "n_estimators": self._xgb.best_iteration + 1
            if hasattr(self._xgb, "best_iteration") and self._xgb.best_iteration
            else self.xgb_params["n_estimators"],
            "early_stopping_rounds": None,
        })
        self._calibrated = CalibratedClassifierCV(
            estimator=xgb_for_cal,
            method="sigmoid",
            cv=3,
        )
        cal_fit_params = {"sample_weight": sw_fit} if sw_fit is not None else {}
        self._calibrated.fit(X_fit, y_fit, **cal_fit_params)
        self._is_fitted = True
        logger.info("[%s] Fit and calibration complete.", self.model_type)
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return calibrated probability estimates.

        Args:
            X: Feature DataFrame.

        Returns:
            2-D array shape (n_samples, 2); [:, 1] is P(positive class).
        """
        self._check_fitted()
        X_val = X[self._feature_cols]
        return self._calibrated.predict_proba(X_val)

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """
        Return XGBoost feature importances ranked descending.

        Importances are averaged across the calibration fold estimators.

        Args:
            importance_type: One of 'gain', 'weight', 'cover'.

        Returns:
            pd.Series indexed by feature name.
        """
        self._check_fitted()
        fi_list = []
        for est in self._calibrated.calibrated_classifiers_:
            xgb = est.estimator
            if hasattr(xgb, "get_booster"):
                scores = xgb.get_booster().get_score(importance_type=importance_type)
                fi_list.append(scores)

        if not fi_list:
            # Fallback to the unfitted XGBoost from the base fit
            if self._xgb and hasattr(self._xgb, "feature_importances_"):
                return pd.Series(
                    self._xgb.feature_importances_, index=self._feature_cols
                ).sort_values(ascending=False)
            return pd.Series(dtype=float)

        # Union of all features across folds, average where present
        all_features = set()
        for d in fi_list:
            all_features.update(d.keys())
        agg = {
            f: float(np.mean([d.get(f, 0.0) for d in fi_list]))
            for f in all_features
        }
        return pd.Series(agg).sort_values(ascending=False)

    # ------------------------------------------------------------------
    # Save (version-stamped)
    # ------------------------------------------------------------------

    def save(self, artifacts_dir: str = ARTIFACTS_DIR) -> str:
        """
        Save the calibrated model to disk with a timestamp version tag.

        Args:
            artifacts_dir: Directory for saving artifact files.

        Returns:
            Path to the saved file.

        Raises:
            RuntimeError: If model not fitted.
        """
        import pickle

        self._check_fitted()
        os.makedirs(artifacts_dir, exist_ok=True)

        ts = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.model_version = f"{self.model_type}_{ts}"
        filename = f"{self.model_version}.pkl"
        filepath = os.path.join(artifacts_dir, filename)

        artifact = {
            "model_type": self.model_type,
            "version": self.model_version,
            "feature_cols": self._feature_cols,
            "calibrated": self._calibrated,
            "train_auc": self.train_auc,
            "cv_auc": self.cv_auc,
            "saved_at": ts,
        }
        with open(filepath, "wb") as fh:
            pickle.dump(artifact, fh)

        logger.info("[%s] Saved model to %s", self.model_type, filepath)
        return filepath

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, filepath: str) -> "XGBoostMLBModel":
        """
        Load a previously saved model artifact.

        Args:
            filepath: Path to the .pkl file.

        Returns:
            Fitted XGBoostMLBModel instance.
        """
        import pickle

        with open(filepath, "rb") as fh:
            artifact = pickle.load(fh)

        instance = cls(model_type=artifact["model_type"])
        instance._calibrated = artifact["calibrated"]
        instance._feature_cols = artifact["feature_cols"]
        instance.train_auc = artifact.get("train_auc", 0.0)
        instance.cv_auc = artifact.get("cv_auc", 0.0)
        instance.model_version = artifact.get("version", "")
        instance._is_fitted = True
        logger.info(
            "Loaded XGBoost model '%s' from %s", instance.model_type, filepath
        )
        return instance

    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._is_fitted or self._calibrated is None:
            raise RuntimeError(
                f"[{self.model_type}] Model not fitted. Call fit() first."
            )
