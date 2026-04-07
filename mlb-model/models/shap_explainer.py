"""
models/shap_explainer.py
SHAP-based explainability for the MLB prediction model.
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Any

import numpy as np
import pandas as pd
import shap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SHAP_TOP_N_FEATURES

logger = logging.getLogger(__name__)

# ── Human-readable feature labels ─────────────────────────────────────────────
FEATURE_LABELS: dict[str, str] = {
    # Umpire
    "ump_run_environment_factor": "Umpire run environment factor",
    "ump_k_rate_boost": "Umpire strikeout rate boost",
    # Weather / venue
    "wind_out": "Wind blowing out (hitter-friendly)",
    "wind_speed_mph": "Wind speed (mph)",
    "is_coors": "Coors Field game",
    "temperature_f": "Temperature (°F)",
    "precipitation_prob": "Precipitation probability",
    # Park
    "park_run_factor": "Park run factor",
    "park_hr_factor": "Park home run factor",
    "is_hitters_park": "Hitter-friendly park",
    "is_pitchers_park": "Pitcher-friendly park",
    # Roster instability
    "home_trade_instability": "Home team trade instability",
    "away_trade_instability": "Away team trade instability",
    # Game format
    "is_seven_inning_game": "Seven-inning game (doubleheader)",
    "is_doubleheader": "Doubleheader",
    # Starting pitchers
    "home_sp_effective_xfip": "Home SP effective xFIP",
    "away_sp_effective_xfip": "Away SP effective xFIP",
    "is_opener_home": "Home team using opener",
    "is_opener_away": "Away team using opener",
    # Bullpens
    "home_bullpen_depth_score": "Home bullpen depth score",
    "away_bullpen_depth_score": "Away bullpen depth score",
    # Catcher framing
    "home_catcher_framing_runs_per_game": "Home catcher framing runs/game",
    "away_catcher_framing_runs_per_game": "Away catcher framing runs/game",
    # Lineup / batting
    "home_wrc_vs_hand": "Home wRC+ vs. pitcher hand",
    "away_wrc_vs_hand": "Away wRC+ vs. pitcher hand",
    "wrc_matchup_diff": "wRC+ matchup differential",
    "home_barrel_rate": "Home team barrel rate",
    "away_barrel_rate": "Away team barrel rate",
    "home_xwOBA": "Home team xwOBA",
    "away_xwOBA": "Away team xwOBA",
    # Time zone / schedule
    "is_west_coast_early_start": "West Coast early-start game",
    "timezone_diff": "Time zone differential",
    # Callup uncertainty
    "home_sp_callup_ci_widening": "Home SP callup CI widening",
    "away_sp_callup_ci_widening": "Away SP callup CI widening",
    # Market signals
    "steam_flag": "Steam move detected",
    "reverse_line_movement_flag": "Reverse line movement",
    # Rule changes / calendar
    "is_post_rule_change": "Post rule-change era",
    "is_september": "September (roster expansion)",
}

# ── Feature groupings for attribution ─────────────────────────────────────────
DEFAULT_FEATURE_GROUPS: dict[str, list[str]] = {
    "Starting Pitching": [
        "home_sp_effective_xfip", "away_sp_effective_xfip",
        "is_opener_home", "is_opener_away",
        "home_sp_callup_ci_widening", "away_sp_callup_ci_widening",
    ],
    "Offense / Lineup": [
        "home_wrc_vs_hand", "away_wrc_vs_hand", "wrc_matchup_diff",
        "home_barrel_rate", "away_barrel_rate",
        "home_xwOBA", "away_xwOBA",
    ],
    "Bullpen": [
        "home_bullpen_depth_score", "away_bullpen_depth_score",
    ],
    "Park / Venue": [
        "park_run_factor", "park_hr_factor",
        "is_hitters_park", "is_pitchers_park", "is_coors",
    ],
    "Weather": [
        "wind_out", "wind_speed_mph", "temperature_f", "precipitation_prob",
    ],
    "Umpire": [
        "ump_run_environment_factor", "ump_k_rate_boost",
    ],
    "Catcher Framing": [
        "home_catcher_framing_runs_per_game",
        "away_catcher_framing_runs_per_game",
    ],
    "Roster Instability": [
        "home_trade_instability", "away_trade_instability",
    ],
    "Market Signals": [
        "steam_flag", "reverse_line_movement_flag",
    ],
    "Schedule / Context": [
        "is_seven_inning_game", "is_doubleheader",
        "is_west_coast_early_start", "timezone_diff",
        "is_post_rule_change", "is_september",
    ],
}


class MLBSHAPExplainer:
    """
    SHAP-based explainability wrapper for the XGBoost component of the ensemble.
    """

    def __init__(self, xgb_model: Any) -> None:
        """
        Parameters
        ----------
        xgb_model : fitted XGBoost model wrapper with:
                    .model  – the raw xgboost.Booster or sklearn-API model
                    .feature_cols – list of feature column names (optional)
        """
        self.xgb_model = xgb_model

        # Extract raw model
        raw_model = getattr(xgb_model, "model", xgb_model)
        self.explainer = shap.TreeExplainer(raw_model)

        # Feature columns
        if hasattr(xgb_model, "feature_cols") and xgb_model.feature_cols:
            self.feature_cols: list[str] = list(xgb_model.feature_cols)
        else:
            self.feature_cols = []

    # ── Public methods ─────────────────────────────────────────────────────────

    def explain_prediction(self, features_dict: dict) -> dict:
        """
        Generate a full SHAP explanation for a single game prediction.

        Parameters
        ----------
        features_dict : dict  Feature dict for one game

        Returns
        -------
        dict with keys:
            base_value          float  – expected model output (log-odds or prob)
            predicted_prob      float  – model output for this sample
            shap_values         dict   – {feature_name: shap_value}
            top_n               list   – top N features sorted by |SHAP| value
            group_attribution   dict   – SHAP totals by group
            data_quality_warning str | None
        """
        X, cols = self._dict_to_array(features_dict)
        shap_vals, base_value, predicted_prob, warning = self._compute_shap(X, cols)

        shap_dict = dict(zip(cols, shap_vals))

        top_n = self._top_n_features(shap_dict, features_dict)

        group_attr = compute_group_shap_attribution(shap_dict, DEFAULT_FEATURE_GROUPS)

        return {
            "base_value": float(base_value),
            "predicted_prob": float(predicted_prob),
            "shap_values": shap_dict,
            "top_n": top_n,
            "group_attribution": group_attr,
            "data_quality_warning": warning,
        }

    def explain_total_prediction(self, features_dict: dict) -> dict:
        """
        Approximate SHAP explanation for the Poisson total model.

        Because TreeExplainer does not natively support arbitrary Poisson
        regressors, this method uses the XGBoost model as a proxy (features
        that drive run-scoring overlap heavily) and scales SHAP values by the
        total_lambda / moneyline ratio.

        Parameters
        ----------
        features_dict : dict  Must include 'total_lambda' for scaling

        Returns
        -------
        Same structure as explain_prediction, with an added 'approximate' flag.
        """
        result = self.explain_prediction(features_dict)

        total_lambda = float(features_dict.get("total_lambda", 8.5))
        # Scale SHAP values so they reflect expected runs rather than win prob
        scale = total_lambda / 2.0  # rough: each team contributes ~lambda/2 runs
        scaled_shap = {k: v * scale for k, v in result["shap_values"].items()}

        result["shap_values"] = scaled_shap
        result["approximate"] = True
        result["top_n"] = self._top_n_features(scaled_shap, features_dict)
        result["group_attribution"] = compute_group_shap_attribution(
            scaled_shap, DEFAULT_FEATURE_GROUPS
        )
        return result

    def batch_explain(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute SHAP values for every row in features_df.

        Parameters
        ----------
        features_df : pd.DataFrame  One row per game, columns = features

        Returns
        -------
        pd.DataFrame with one SHAP column per feature (prefix: 'shap_')
        """
        if features_df.empty:
            return pd.DataFrame()

        cols = list(features_df.columns)
        X = features_df[cols].values.astype(np.float64)

        try:
            shap_values = self.explainer.shap_values(X)
            # Binary classifier: shap_values may be a list [neg_class, pos_class]
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        except Exception as exc:
            logger.error("batch_explain SHAP computation failed: %s", exc)
            # Return zeros
            shap_values = np.zeros_like(X)

        shap_df = pd.DataFrame(
            shap_values,
            columns=[f"shap_{c}" for c in cols],
            index=features_df.index,
        )
        return shap_df

    # ── Private helpers ────────────────────────────────────────────────────────

    def _dict_to_array(
        self, features_dict: dict
    ) -> tuple[np.ndarray, list[str]]:
        """Convert features_dict to (2D array, column list)."""
        if self.feature_cols:
            cols = self.feature_cols
            values = [float(features_dict.get(c, 0.0)) for c in cols]
        else:
            cols = list(features_dict.keys())
            values = []
            for v in features_dict.values():
                try:
                    values.append(float(v))
                except (TypeError, ValueError):
                    values.append(0.0)

        X = np.array(values, dtype=np.float64).reshape(1, -1)
        return X, cols

    def _compute_shap(
        self, X: np.ndarray, cols: list[str]
    ) -> tuple[np.ndarray, float, float, str | None]:
        """
        Run SHAP TreeExplainer on X.

        Returns (shap_values_1d, base_value, predicted_prob, warning_str_or_None)
        """
        warning = None
        try:
            explanation = self.explainer(X)
            # explanation.values shape: (1, n_features) or (1, n_features, n_classes)
            vals = explanation.values
            if vals.ndim == 3:
                # Multi-class: take class 1
                vals = vals[0, :, 1]
            elif vals.ndim == 2:
                vals = vals[0]
            else:
                vals = vals.ravel()

            base_value = float(
                explanation.base_values[0]
                if hasattr(explanation.base_values, "__len__")
                else explanation.base_values
            )
            # Handle multi-class base values
            if isinstance(base_value, (list, np.ndarray)):
                base_value = float(base_value[1])

            # Predicted value = base + sum(shap)
            predicted_raw = base_value + float(np.sum(vals))
            # Convert log-odds to probability if needed
            predicted_prob = _sigmoid_if_needed(predicted_raw)

        except Exception as exc:
            logger.warning("SHAP computation failed: %s. Returning zeros.", exc)
            warning = f"SHAP computation failed: {exc}"
            vals = np.zeros(len(cols), dtype=np.float64)
            base_value = 0.0
            predicted_prob = 0.5

        return vals, base_value, predicted_prob, warning

    def _top_n_features(
        self, shap_dict: dict[str, float], features_dict: dict
    ) -> list[dict]:
        """Return top-N features sorted by absolute SHAP value."""
        sorted_feats = sorted(
            shap_dict.items(), key=lambda kv: abs(kv[1]), reverse=True
        )[:SHAP_TOP_N_FEATURES]

        result = []
        for feat_name, sv in sorted_feats:
            feat_val = features_dict.get(feat_name, None)
            label_dict = _human_readable_feature(feat_name, feat_val, sv)
            result.append(label_dict)
        return result


# ── Module-level functions ────────────────────────────────────────────────────

def _human_readable_feature(
    feature_name: str,
    feature_value: Any,
    shap_value: float,
) -> dict:
    """
    Create a human-readable feature explanation dict.

    Parameters
    ----------
    feature_name  : str    Raw feature name
    feature_value : any    Actual value of the feature for this game
    shap_value    : float  SHAP value (positive = increases home-win prob)

    Returns
    -------
    dict with keys:
        feature       : str   Raw feature name
        shap_value    : float
        direction     : str   'increases_home_win' | 'decreases_home_win'
        feature_value : any   Actual feature value
        human_label   : str   Readable description from FEATURE_LABELS
    """
    label = FEATURE_LABELS.get(feature_name, feature_name.replace("_", " ").title())
    direction = "increases_home_win" if shap_value >= 0 else "decreases_home_win"
    return {
        "feature": feature_name,
        "shap_value": round(float(shap_value), 6),
        "direction": direction,
        "feature_value": feature_value,
        "human_label": label,
    }


def compute_group_shap_attribution(
    shap_values_dict: dict[str, float],
    feature_groups: dict[str, list[str]],
) -> dict:
    """
    Sum absolute SHAP values by feature group.

    Features not present in any group are collected under 'Other'.

    Parameters
    ----------
    shap_values_dict : dict  {feature_name: shap_value}
    feature_groups   : dict  {group_name: [feature_name, ...]}

    Returns
    -------
    dict with keys:
        group_totals : {group_name: sum_of_abs_shap}
        group_pct    : {group_name: percentage_of_total}
        sorted       : list of (group_name, total) sorted by total desc
    """
    assigned: set[str] = set()
    group_totals: dict[str, float] = {}

    for group_name, feat_list in feature_groups.items():
        total = 0.0
        for feat in feat_list:
            if feat in shap_values_dict:
                total += abs(shap_values_dict[feat])
                assigned.add(feat)
        group_totals[group_name] = total

    # Collect unassigned features
    other_total = sum(
        abs(v) for k, v in shap_values_dict.items() if k not in assigned
    )
    if other_total > 0:
        group_totals["Other"] = other_total

    grand_total = sum(group_totals.values())

    if grand_total > 0:
        group_pct = {k: round(v / grand_total * 100, 2) for k, v in group_totals.items()}
    else:
        group_pct = {k: 0.0 for k in group_totals}

    sorted_groups = sorted(group_totals.items(), key=lambda kv: kv[1], reverse=True)

    return {
        "group_totals": {k: round(v, 6) for k, v in group_totals.items()},
        "group_pct": group_pct,
        "sorted": sorted_groups,
    }


# ── Utilities ─────────────────────────────────────────────────────────────────

def _sigmoid_if_needed(x: float) -> float:
    """
    Convert to probability.  If x looks like log-odds (outside [0, 1]) apply
    sigmoid; otherwise return as-is.
    """
    if 0.0 <= x <= 1.0:
        return x
    return float(1.0 / (1.0 + np.exp(-x)))
