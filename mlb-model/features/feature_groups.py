"""
Feature group definitions and SHAP attribution aggregation.

Groups related features into logical buckets for interpretability reporting.
SHAP attribution is summed by group to show which domain areas drive predictions
most strongly.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature Group Definitions
# ---------------------------------------------------------------------------
# Each key is a group label; each value is a list of feature name substrings
# (or exact names) that belong to that group. The attribution functions use
# substring matching so that dynamically-named features (e.g. 'home_sp_xfip',
# 'away_sp_xfip') are captured by the pattern 'sp_xfip'.
# ---------------------------------------------------------------------------

FEATURE_GROUPS: dict[str, list[str]] = {
    "pitching": [
        "sp_effective_xfip",
        "sp_xfip",
        "sp_era",
        "sp_fip",
        "sp_k_bb_pct",
        "sp_whip",
        "sp_gb_rate",
        "sp_k_rate",
        "sp_bb_rate",
        "sp_stress_index",
        "sp_fatigue",
        "sp_days_rest",
        "sp_last_start_pitches",
        "sp_innings",
        "expected_sp_innings",
        "opener_confidence",
        "is_opener",
        "callup_uncertainty",
        "is_fresh_callup",
        "sample_size_flag",
        "mlb_ip",
    ],
    "bullpen": [
        "bullpen_xfip",
        "bullpen_depth",
        "closer_available",
        "bullpen_warning",
        "bullpen_availability",
        "bullpen_depletion",
        "game2_bullpen_depletion",
        "bullpen_pitches_last_3d",
        "bullpen_era",
        "high_leverage_reliever",
    ],
    "offense": [
        "wrc_plus",
        "wrc_vs_hand",
        "wrc_vs_L",
        "wrc_vs_R",
        "platoon_wrc",
        "lineup_ops",
        "lineup_obp",
        "lineup_slg",
        "lineup_avg",
        "lineup_k_rate",
        "lineup_bb_rate",
        "lineup_hr_rate",
        "lineup_babip",
        "lineup_xwoba",
        "matchup_edge",
        "batting_order",
    ],
    "park_weather": [
        "park_run_factor",
        "park_hr_factor",
        "park_hit_factor",
        "park_factor",
        "ump_run_environment",
        "ump_k_rate",
        "ump_over_hit",
        "run_environment",
        "temperature",
        "wind_speed",
        "wind_direction",
        "humidity",
        "precipitation",
        "is_dome",
        "roof_closed",
        "altitude",
        "precip_probability",
        "rain_delay_risk",
        "weather",
    ],
    "umpire": [
        "ump_run_environment_factor",
        "ump_k_rate_boost",
        "ump_over_hit_rate",
        "crew_check_swing_call_rate",
        "crew_consistency_score",
        "ump_sample_size",
        "ump_found",
        "ump_name",
    ],
    "catcher_framing": [
        "framing_runs",
        "framing_runs_pg",
        "catcher_framing",
        "catcher_pop_time",
        "catcher_era_impact",
        "catcher_stolen_base_rate",
        "catcher_framing_percentile",
    ],
    "situational": [
        "is_day_game",
        "game_hour_local",
        "is_getaway_day",
        "month",
        "day_of_week",
        "is_weekend",
        "is_september",
        "is_postseason",
        "is_doubleheader",
        "game_number",
        "is_seven_inning_game",
        "innings_scale_factor",
        "pythagorean_win_pct",
        "base_runs",
    ],
    "travel": [
        "timezone_diff",
        "is_west_coast_early_start",
        "away_cumulative_road_days",
        "is_red_eye_risk",
        "rest_days_home",
        "rest_days_away",
        "is_home_back_to_back",
        "is_away_back_to_back",
        "travel_distance",
        "consecutive_road_games",
    ],
    "market": [
        "open_line",
        "current_line",
        "line_movement",
        "steam_move",
        "public_bet_pct",
        "sharp_money_pct",
        "implied_prob",
        "closing_line_value",
        "clv",
        "juice",
        "vig",
        "reverse_line_movement",
        "book_consensus",
        "pinnacle_line",
    ],
    "era": [
        "is_post_rule_change",
        "is_pre_rule_change",
        "is_2021_dead_ball",
        "is_2022_dead_ball",
        "era_label",
        "sample_weight",
        "era_",
    ],
    "instability": [
        "trade_instability",
        "ci_widening_factor",
        "significant_trade",
        "stale_data_ci_penalty",
        "any_critical_data_stale",
        "data_freshness",
        "injury_impact",
        "il_stints",
        "roster_uncertainty",
    ],
}


def _feature_to_group_map(feature_groups: dict[str, list[str]]) -> dict[str, str]:
    """
    Build a lookup dict from feature name → group name using substring matching.

    A feature belongs to the first group whose pattern list contains a substring
    that appears in the feature name (case-insensitive). Features not matching
    any group are assigned to 'other'.
    """
    mapping: dict[str, str] = {}

    # Pre-build list of (group, pattern) for ordered matching
    group_patterns: list[tuple[str, str]] = []
    for group, patterns in feature_groups.items():
        for pat in patterns:
            group_patterns.append((group, pat.lower()))

    def _assign_group(feature_name: str) -> str:
        fl = feature_name.lower()
        for group, pat in group_patterns:
            if pat in fl:
                return group
        return "other"

    return _assign_group  # Return the closure, not a prebuilt dict


def compute_group_shap_attribution(
    shap_values_dict: dict[str, float],
    feature_groups: dict[str, list[str]] = FEATURE_GROUPS,
) -> dict:
    """
    Aggregate absolute SHAP values by feature group for a single prediction.

    For each feature in shap_values_dict, the function determines which group
    it belongs to (via substring matching against feature_groups patterns) and
    accumulates |SHAP| into the group total.

    Args:
        shap_values_dict: Dict mapping feature_name → SHAP value (signed float).
            The SHAP value for each feature reflects its contribution to the
            model's prediction for one game.
        feature_groups: Feature group definitions (defaults to FEATURE_GROUPS).

    Returns:
        Dict with keys:
            - group_totals (dict[str, float]): Sum of |SHAP| per group.
            - group_pct (dict[str, float]): Each group's share of total |SHAP| (0–1).
            - sorted (list[tuple[str, float]]): Groups sorted by descending |SHAP|.
    """
    if not shap_values_dict:
        logger.warning("compute_group_shap_attribution: empty shap_values_dict")
        return {"group_totals": {}, "group_pct": {}, "sorted": []}

    assign_group = _feature_to_group_map(feature_groups)

    # Initialise group totals (include 'other' for unmatched features)
    group_totals: dict[str, float] = {g: 0.0 for g in feature_groups}
    group_totals["other"] = 0.0

    for feature, shap_val in shap_values_dict.items():
        group = assign_group(feature)
        group_totals[group] = group_totals.get(group, 0.0) + abs(float(shap_val))

    # Remove empty groups for cleaner output
    group_totals = {g: v for g, v in group_totals.items() if v > 0.0}

    total_shap = sum(group_totals.values())
    if total_shap == 0.0:
        group_pct = {g: 0.0 for g in group_totals}
    else:
        group_pct = {
            g: round(v / total_shap, 4) for g, v in group_totals.items()
        }

    sorted_groups = sorted(group_totals.items(), key=lambda x: x[1], reverse=True)

    result = {
        "group_totals": {g: round(v, 4) for g, v in group_totals.items()},
        "group_pct": group_pct,
        "sorted": sorted_groups,
    }

    logger.debug(
        "compute_group_shap_attribution: %d features → %d groups; "
        "top group: %s (%.1f%%)",
        len(shap_values_dict),
        len(group_totals),
        sorted_groups[0][0] if sorted_groups else "none",
        sorted_groups[0][1] / total_shap * 100 if sorted_groups and total_shap > 0 else 0.0,
    )
    return result


def group_attribution_report(
    all_predictions_shap_df: pd.DataFrame,
    feature_groups: dict[str, list[str]] = FEATURE_GROUPS,
) -> pd.DataFrame:
    """
    Aggregate SHAP group attributions across all historical predictions.

    Each row in all_predictions_shap_df corresponds to one game prediction,
    with columns for each feature's SHAP value. This function computes the
    mean absolute SHAP by group across all predictions.

    Args:
        all_predictions_shap_df: DataFrame where:
            - Each row is one game/prediction.
            - Each column is a feature name with its SHAP value for that game.
            - Optional 'game_id' or 'game_date' columns are preserved but
              excluded from SHAP computation.
        feature_groups: Feature group definitions.

    Returns:
        DataFrame with columns:
            - group (str): Feature group name.
            - mean_abs_shap (float): Mean |SHAP| across all predictions.
            - total_abs_shap (float): Sum of |SHAP| across all predictions.
            - pct_of_total (float): Group's share of total mean |SHAP|.
            - n_features (int): Number of features mapped to this group.
        Sorted by mean_abs_shap descending.
    """
    if all_predictions_shap_df is None or all_predictions_shap_df.empty:
        logger.warning("group_attribution_report: all_predictions_shap_df is empty")
        return pd.DataFrame(
            columns=["group", "mean_abs_shap", "total_abs_shap", "pct_of_total", "n_features"]
        )

    # Exclude non-SHAP metadata columns
    exclude_cols = {"game_id", "game_date", "home_team", "away_team", "season", "prediction"}
    feature_cols = [c for c in all_predictions_shap_df.columns if c not in exclude_cols]

    assign_group = _feature_to_group_map(feature_groups)

    # Map each feature column to its group
    group_feature_map: dict[str, list[str]] = {g: [] for g in feature_groups}
    group_feature_map["other"] = []

    for col in feature_cols:
        group = assign_group(col)
        group_feature_map.setdefault(group, []).append(col)

    records = []
    shap_df = all_predictions_shap_df[feature_cols].apply(pd.to_numeric, errors="coerce")

    for group, cols in group_feature_map.items():
        if not cols:
            continue
        valid_cols = [c for c in cols if c in shap_df.columns]
        if not valid_cols:
            continue

        abs_shap = shap_df[valid_cols].abs()
        mean_abs = float(abs_shap.values.mean())
        total_abs = float(abs_shap.values.sum())

        records.append(
            {
                "group": group,
                "mean_abs_shap": round(mean_abs, 6),
                "total_abs_shap": round(total_abs, 4),
                "n_features": len(valid_cols),
            }
        )

    if not records:
        logger.warning("group_attribution_report: no groups had matching features")
        return pd.DataFrame(
            columns=["group", "mean_abs_shap", "total_abs_shap", "pct_of_total", "n_features"]
        )

    result_df = pd.DataFrame(records).sort_values("mean_abs_shap", ascending=False)
    result_df = result_df.reset_index(drop=True)

    # Compute pct_of_total
    total_mean = result_df["mean_abs_shap"].sum()
    if total_mean > 0:
        result_df["pct_of_total"] = (result_df["mean_abs_shap"] / total_mean).round(4)
    else:
        result_df["pct_of_total"] = 0.0

    logger.debug(
        "group_attribution_report: %d predictions, %d feature cols, %d groups; "
        "top group: %s",
        len(all_predictions_shap_df),
        len(feature_cols),
        len(result_df),
        result_df.iloc[0]["group"] if not result_df.empty else "none",
    )
    return result_df
