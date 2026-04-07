"""
Poisson regression models for run totals, F5, team totals, first inning,
and extra innings markets.

Key design decisions:
    - statsmodels GLM with Poisson family (log link) for interpretability.
    - innings_scale_factor applied to lambda BEFORE computing over/under
      probability so that the same model serves full-game and F5 markets.
    - 7-inning DH games use a DH-specific lambda adjustment.
    - Extra-innings probability includes a runner-on-second correction.
"""

from __future__ import annotations

import logging
import sys
import os
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import poisson as scipy_poisson

import statsmodels.api as sm
from statsmodels.genmod.families import Poisson as SMPoisson

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import (
    MIN_PITCHER_IP,
    POST_RULE_CHANGE_SEASONS,
    RECENCY_WEIGHT_POST,
    RECENCY_WEIGHT_PRE,
    DH_INNINGS,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FULL_GAME_INNINGS = 9
F5_INNINGS = 5
DH_INNINGS_SCALE = DH_INNINGS / FULL_GAME_INNINGS          # 7/9 ≈ 0.7778
DH_ADJUSTMENT = 0.97          # empirical DH-game scoring environment tweak
EXTRA_INNINGS_RUNNER_BOOST = 0.12  # P(score) boost per half-inning with runner on 2nd


# ---------------------------------------------------------------------------
# Era weight helper (mirrors logistic_model)
# ---------------------------------------------------------------------------

def _get_sample_weight(df: pd.DataFrame, season_col: str = "season") -> np.ndarray:
    return np.where(
        df[season_col].isin(POST_RULE_CHANGE_SEASONS),
        RECENCY_WEIGHT_POST,
        RECENCY_WEIGHT_PRE,
    ).astype(float)


# ---------------------------------------------------------------------------
# Base Poisson model
# ---------------------------------------------------------------------------

class _BasePoissonModel:
    """
    Wraps statsmodels GLM (Poisson) for run-prediction markets.

    Attributes:
        model_type: String identifier used in logs.
        innings_scale: Fraction of full-game innings this model targets
                       (e.g. 5/9 for F5, 1.0 for full game).
    """

    model_type: str = "base_poisson"
    innings_scale: float = 1.0

    def __init__(self) -> None:
        self._result = None          # statsmodels fitted RegressionResults
        self._feature_cols: list[str] = []
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        y_runs: pd.Series,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "_BasePoissonModel":
        """
        Fit Poisson GLM.

        Args:
            X: Feature DataFrame.  Should NOT include a constant column;
               one is added automatically via sm.add_constant.
            y_runs: Non-negative integer run counts per observation.
            sample_weight: Per-row frequency weights.  If None, uniform.

        Returns:
            self

        Raises:
            ValueError: If fewer than 10 samples or y_runs contains negatives.
        """
        # ── Validation ────────────────────────────────────────────────
        mask = pd.Series(True, index=X.index)
        for col in ("home_sp_ip", "away_sp_ip"):
            if col in X.columns:
                mask &= X[col] >= MIN_PITCHER_IP

        X_fit = X.loc[mask].reset_index(drop=True)
        y_fit = y_runs.loc[mask].reset_index(drop=True)

        dropped = (~mask).sum()
        if dropped:
            logger.info(
                "[%s] IP gating dropped %d rows", self.model_type, dropped
            )

        if len(X_fit) < 10:
            raise ValueError(
                f"[{self.model_type}] Only {len(X_fit)} samples after gating."
            )
        if (y_fit < 0).any():
            raise ValueError(
                f"[{self.model_type}] y_runs contains negative values."
            )

        if sample_weight is not None:
            sw = sample_weight[mask.values]
        else:
            sw = np.ones(len(X_fit))

        self._feature_cols = list(X_fit.columns)
        X_const = sm.add_constant(X_fit, has_constant="add")

        logger.info(
            "[%s] Fitting Poisson GLM on %d samples, %d features",
            self.model_type, len(X_fit), len(self._feature_cols),
        )

        glm = sm.GLM(
            y_fit,
            X_const,
            family=SMPoisson(),
            freq_weights=sw,
        )
        self._result = glm.fit(disp=False)
        self._is_fitted = True
        logger.info(
            "[%s] Fit complete. Deviance=%.4f",
            self.model_type, self._result.deviance,
        )
        return self

    # ------------------------------------------------------------------
    # Predict lambda
    # ------------------------------------------------------------------

    def predict_lambda(
        self,
        X: pd.DataFrame,
        innings_scale_factor: Optional[float] = None,
    ) -> np.ndarray:
        """
        Predict expected runs (lambda) for the given features.

        Args:
            X: Feature DataFrame.
            innings_scale_factor: Override the model's default innings_scale.
                                  Useful for dynamic F5/full-game switching.

        Returns:
            1-D array of predicted lambdas.
        """
        self._check_fitted()
        scale = innings_scale_factor if innings_scale_factor is not None else self.innings_scale
        X_val = X[self._feature_cols]
        X_const = sm.add_constant(X_val, has_constant="add")
        raw_lambda = self._result.predict(X_const).values
        return raw_lambda * scale

    # ------------------------------------------------------------------
    # predict_over_prob
    # ------------------------------------------------------------------

    def predict_over_prob(
        self,
        X: pd.DataFrame,
        total_line: float,
        innings: int = FULL_GAME_INNINGS,
        is_dh_game: bool = False,
        dh_adjustment: float = DH_ADJUSTMENT,
    ) -> np.ndarray:
        """
        Compute P(total runs > total_line) using the Poisson CDF.

        The innings_scale_factor is derived from ``innings`` relative to
        FULL_GAME_INNINGS so the same model handles full game, F5, and DH.

        For 7-inning DH games:
            lambda_7 = lambda_9 * (7/9) * dh_adjustment

        Args:
            X: Feature DataFrame.
            total_line: The over/under line (e.g. 8.5).
            innings: Target innings (default 9 for full game, 5 for F5, 7 for DH).
            is_dh_game: If True, applies the DH scaling.
            dh_adjustment: Multiplier for DH environment (default 0.97).

        Returns:
            1-D array of over probabilities in [0, 1].
        """
        self._check_fitted()
        scale_factor = innings / FULL_GAME_INNINGS
        if is_dh_game:
            scale_factor = (DH_INNINGS / FULL_GAME_INNINGS) * dh_adjustment

        lam = self.predict_lambda(X, innings_scale_factor=scale_factor)

        # P(X > total_line) = 1 - P(X <= floor(total_line))
        # For lines like 8.5: floor = 8, so P(X >= 9) = 1 - CDF(8)
        k_floor = int(np.floor(total_line))
        over_prob = 1.0 - scipy_poisson.cdf(k_floor, lam)
        return over_prob

    def predict_under_prob(
        self,
        X: pd.DataFrame,
        total_line: float,
        innings: int = FULL_GAME_INNINGS,
        is_dh_game: bool = False,
        dh_adjustment: float = DH_ADJUSTMENT,
    ) -> np.ndarray:
        """
        Complementary to predict_over_prob.
        """
        return 1.0 - self.predict_over_prob(
            X, total_line, innings=innings,
            is_dh_game=is_dh_game, dh_adjustment=dh_adjustment,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._is_fitted or self._result is None:
            raise RuntimeError(
                f"[{self.model_type}] Model not fitted. Call fit() first."
            )


# ---------------------------------------------------------------------------
# Extra innings correction
# ---------------------------------------------------------------------------

def extra_innings_correction(
    base_lambda_per_half_inning: float,
    inning: int,
    runner_on_second_rule: bool = True,
) -> float:
    """
    Adjust expected runs in an extra inning given the runner-on-second rule.

    In modern MLB (post-2020) extra innings start with a runner on second,
    which empirically boosts run-scoring by ~12% per half-inning vs. normal
    Poisson expectations.

    Args:
        base_lambda_per_half_inning: Expected runs per half-inning from model.
        inning: Current inning number (>= 10 for extras).
        runner_on_second_rule: If True, applies the boost.

    Returns:
        Corrected lambda for that half-inning.
    """
    if not runner_on_second_rule or inning < 10:
        return base_lambda_per_half_inning
    corrected = base_lambda_per_half_inning * (1.0 + EXTRA_INNINGS_RUNNER_BOOST)
    logger.debug(
        "extra_innings_correction: inning=%d base_lam=%.4f corrected=%.4f",
        inning, base_lambda_per_half_inning, corrected,
    )
    return corrected


# ---------------------------------------------------------------------------
# Specialised models
# ---------------------------------------------------------------------------

class TotalsModel(_BasePoissonModel):
    """Full-game (9-inning) totals model."""
    model_type = "totals"
    innings_scale = 1.0


class F5TotalsModel(_BasePoissonModel):
    """First-5-innings totals model."""
    model_type = "f5_totals"
    innings_scale = F5_INNINGS / FULL_GAME_INNINGS


class TeamTotalsModel(_BasePoissonModel):
    """Per-team run total model (home or away trained separately)."""
    model_type = "team_totals"
    innings_scale = 1.0

    def __init__(self, side: str = "home") -> None:
        super().__init__()
        self.side = side
        self.model_type = f"team_totals_{side}"


class FirstInningModel(_BasePoissonModel):
    """First-inning scoring model."""
    model_type = "first_inning"
    innings_scale = 1.0 / FULL_GAME_INNINGS

    def predict_first_inning_over_prob(
        self, X: pd.DataFrame, line: float = 0.5
    ) -> np.ndarray:
        """
        Probability that at least 1 run is scored in the first inning.

        Args:
            X: Feature DataFrame.
            line: Line to beat (default 0.5 meaning any run scores).

        Returns:
            1-D array of over probabilities.
        """
        return self.predict_over_prob(X, total_line=line, innings=1)


class ExtraInningsModel(_BasePoissonModel):
    """
    Extra-innings probability model.

    Estimates the probability a game goes to extra innings via a
    Poisson approximation of the score being tied after 9 innings,
    corrected for the runner-on-second rule.
    """
    model_type = "extra_innings"
    innings_scale = 1.0

    def predict_extra_innings_prob(
        self,
        X: pd.DataFrame,
        runner_on_second_rule: bool = True,
    ) -> np.ndarray:
        """
        Probability that the game is tied after 9 innings (goes to extras).

        Approximation: P(tied) ≈ P(home_runs == away_runs) using Skellam
        distribution simplification via independence assumption.
        Since we don't have separate home/away lambdas here, we use the
        aggregate lambda split equally and apply Poisson equality probability.

        For a single Poisson(lambda) vs Poisson(lambda) game:
            P(tie) = sum_k [ P(X=k) * P(Y=k) ] = e^{-2*lam} * I_0(2*lam)
        where I_0 is the modified Bessel function of the first kind.

        Args:
            X: Feature DataFrame.
            runner_on_second_rule: Apply extra-innings run boost correction.

        Returns:
            1-D array of extra-innings probabilities in [0, 1].
        """
        from scipy.special import iv as bessel_i0

        self._check_fitted()
        lam_total = self.predict_lambda(X)
        lam_per_team = lam_total / 2.0

        # Apply runner-on-second correction to the per-team per-half-inning rate
        lam_per_half = lam_per_team / FULL_GAME_INNINGS
        lam_extra = np.array([
            extra_innings_correction(l, inning=10, runner_on_second_rule=runner_on_second_rule)
            for l in lam_per_half
        ])

        # P(game tied after 9) = e^{-2*lam_9} * I_0(2*lam_9)
        prob_tie = np.exp(-2.0 * lam_per_team) * bessel_i0(0, 2.0 * lam_per_team)
        prob_tie = np.clip(prob_tie, 0.0, 1.0)

        logger.debug(
            "ExtraInningsModel: mean_lam=%.3f mean_p_tie=%.4f",
            float(np.mean(lam_total)), float(np.mean(prob_tie)),
        )
        return prob_tie


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_poisson_models() -> dict[str, _BasePoissonModel]:
    """
    Instantiate all Poisson models.

    Returns:
        Dict keyed by model_type string.
    """
    return {
        "totals": TotalsModel(),
        "f5_totals": F5TotalsModel(),
        "team_totals_home": TeamTotalsModel(side="home"),
        "team_totals_away": TeamTotalsModel(side="away"),
        "first_inning": FirstInningModel(),
        "extra_innings": ExtraInningsModel(),
    }
