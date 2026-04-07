"""
Trade-related feature engineering.

Flags teams that have recently made trades (instability signal) and identifies
significant trades involving high-impact players (wRC+ above threshold).
Also provides utilities to rebuild rolling stats after a trade.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TRADE_DEADLINE_IMPACT_DAYS, TRADE_SIGNIFICANT_WRC_FLOOR

logger = logging.getLogger(__name__)

# Default path for trade log CSV (relative to project root)
DEFAULT_TRADE_LOG_PATH = "data/reference/trade_log.csv"


def load_trade_log(
    trade_log_path: str = DEFAULT_TRADE_LOG_PATH,
) -> Optional[pd.DataFrame]:
    """
    Load the trade log CSV from disk.

    Expected columns:
        - trade_date (str/date-like): Date the trade was completed.
        - player_id (int/str): Traded player identifier.
        - player_name (str): Human-readable name.
        - from_team (str): Team abbreviation the player was traded FROM.
        - to_team (str): Team abbreviation the player was traded TO.
        - wrc_plus (float, optional): Player's wRC+ at time of trade (hitters).
        - role (str, optional): 'hitter', 'starter', 'reliever'.

    Args:
        trade_log_path: Path to the trade log CSV. Relative paths are resolved
            from the project root.

    Returns:
        DataFrame of trades, or an empty DataFrame if the file is not found.
    """
    if not os.path.isabs(trade_log_path):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        trade_log_path = os.path.join(repo_root, trade_log_path)

    if not os.path.exists(trade_log_path):
        logger.warning(
            "load_trade_log: file not found at '%s', returning empty DataFrame",
            trade_log_path,
        )
        return pd.DataFrame(
            columns=[
                "trade_date", "player_id", "player_name",
                "from_team", "to_team", "wrc_plus", "role",
            ]
        )

    try:
        df = pd.read_csv(trade_log_path, parse_dates=["trade_date"])
        logger.debug(
            "load_trade_log: loaded %d trade rows from '%s'", len(df), trade_log_path
        )
        return df
    except Exception as exc:
        logger.error("load_trade_log: failed to read '%s': %s", trade_log_path, exc)
        return pd.DataFrame(
            columns=[
                "trade_date", "player_id", "player_name",
                "from_team", "to_team", "wrc_plus", "role",
            ]
        )


def _team_trades_in_window(
    team: str,
    game_date: datetime,
    trade_log_df: pd.DataFrame,
    window_days: int,
) -> pd.DataFrame:
    """Return trade rows affecting ``team`` within ``window_days`` before game_date."""
    if trade_log_df is None or trade_log_df.empty:
        return pd.DataFrame()

    cutoff = game_date - timedelta(days=window_days)
    game_date_ts = pd.Timestamp(game_date)
    cutoff_ts = pd.Timestamp(cutoff)

    df = trade_log_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    # Trades involving this team (either acquired or gave away) in window
    team_mask = (df["from_team"].str.upper() == team.upper()) | (
        df["to_team"].str.upper() == team.upper()
    )
    date_mask = (df["trade_date"] >= cutoff_ts) & (df["trade_date"] <= game_date_ts)

    return df[team_mask & date_mask]


def compute_trade_features(
    home_team: str,
    away_team: str,
    game_date: datetime | str | pd.Timestamp,
    trade_log_df: pd.DataFrame,
) -> dict:
    """
    Compute trade-related features for a game.

    Checks whether either team has made a trade within TRADE_DEADLINE_IMPACT_DAYS
    of the game date and whether any traded player was a high-impact hitter
    (wRC+ >= TRADE_SIGNIFICANT_WRC_FLOOR).

    Args:
        home_team: Home team abbreviation.
        away_team: Away team abbreviation.
        game_date: Date of the game.
        trade_log_df: DataFrame loaded by load_trade_log().

    Returns:
        Dict with keys:
            - home_trade_instability (bool): Home team traded within impact window.
            - away_trade_instability (bool): Away team traded within impact window.
            - home_ci_widening_factor (float): 1.3 if home instability, else 1.0.
            - away_ci_widening_factor (float): 1.3 if away instability, else 1.0.
            - home_significant_trade (bool): Home team's trade involved a player
              with wRC+ >= TRADE_SIGNIFICANT_WRC_FLOOR.
            - away_significant_trade (bool): Same for away team.
    """
    if isinstance(game_date, str):
        game_date_dt = datetime.fromisoformat(game_date)
    elif isinstance(game_date, pd.Timestamp):
        game_date_dt = game_date.to_pydatetime()
    else:
        game_date_dt = game_date

    home_trades = _team_trades_in_window(
        home_team, game_date_dt, trade_log_df, TRADE_DEADLINE_IMPACT_DAYS
    )
    away_trades = _team_trades_in_window(
        away_team, game_date_dt, trade_log_df, TRADE_DEADLINE_IMPACT_DAYS
    )

    home_trade_instability = not home_trades.empty
    away_trade_instability = not away_trades.empty

    # Significant trade: any traded player has wRC+ above floor
    home_significant_trade = False
    away_significant_trade = False

    if home_trade_instability and "wrc_plus" in home_trades.columns:
        sig = home_trades["wrc_plus"].dropna()
        home_significant_trade = bool((sig >= TRADE_SIGNIFICANT_WRC_FLOOR).any())

    if away_trade_instability and "wrc_plus" in away_trades.columns:
        sig = away_trades["wrc_plus"].dropna()
        away_significant_trade = bool((sig >= TRADE_SIGNIFICANT_WRC_FLOOR).any())

    home_ci_widening_factor = 1.3 if home_trade_instability else 1.0
    away_ci_widening_factor = 1.3 if away_trade_instability else 1.0

    result = {
        "home_trade_instability": home_trade_instability,
        "away_trade_instability": away_trade_instability,
        "home_ci_widening_factor": home_ci_widening_factor,
        "away_ci_widening_factor": away_ci_widening_factor,
        "home_significant_trade": home_significant_trade,
        "away_significant_trade": away_significant_trade,
    }

    logger.debug(
        "compute_trade_features: home=%s(instability=%s sig=%s ci=%.1f) "
        "away=%s(instability=%s sig=%s ci=%.1f)",
        home_team, home_trade_instability, home_significant_trade, home_ci_widening_factor,
        away_team, away_trade_instability, away_significant_trade, away_ci_widening_factor,
    )
    return result


def recompute_rolling_stats_post_trade(
    team: str,
    trade_date: datetime | str | pd.Timestamp,
    stats_df: pd.DataFrame,
    player_ids_traded: list,
) -> pd.DataFrame:
    """
    Rebuild rolling team stats by excluding players traded away after trade_date.

    When a significant player is traded, historical rolling windows that include
    their statistics will overstate the remaining team's true offensive/pitching
    capability. This function removes the traded players from the stats DataFrame
    for dates on or after the trade date and recomputes team-level aggregates.

    The function operates non-destructively and returns a new DataFrame.

    Args:
        team: Team abbreviation whose stats need recomputation.
        trade_date: The effective date of the trade (inclusive).
        stats_df: DataFrame with per-player statistics. Expected columns:
            - player_id (int/str)
            - team (str)
            - game_date (date-like)
            - Any numeric stat columns (e.g. wrc_plus, xfip, ip, etc.)
        player_ids_traded: List of player_ids to exclude post-trade.

    Returns:
        Updated copy of stats_df with traded-player rows nullified/removed for
        dates >= trade_date for the specified team.
    """
    if stats_df is None or stats_df.empty:
        logger.warning("recompute_rolling_stats_post_trade: stats_df is empty")
        return stats_df

    if isinstance(trade_date, str):
        trade_date_ts = pd.Timestamp(trade_date)
    elif isinstance(trade_date, pd.Timestamp):
        trade_date_ts = trade_date
    else:
        trade_date_ts = pd.Timestamp(trade_date)

    df = stats_df.copy()

    required_cols = {"player_id", "game_date"}
    missing = required_cols - set(df.columns)
    if missing:
        logger.warning(
            "recompute_rolling_stats_post_trade: stats_df missing columns %s; "
            "returning original df",
            missing,
        )
        return df

    df["game_date"] = pd.to_datetime(df["game_date"])

    # Identify rows to exclude: traded player + team + post-trade date
    team_col = "team" if "team" in df.columns else None

    if team_col:
        exclude_mask = (
            (df["player_id"].isin(player_ids_traded))
            & (df[team_col].str.upper() == team.upper())
            & (df["game_date"] >= trade_date_ts)
        )
    else:
        exclude_mask = (df["player_id"].isin(player_ids_traded)) & (
            df["game_date"] >= trade_date_ts
        )

    n_excluded = exclude_mask.sum()
    df = df[~exclude_mask].reset_index(drop=True)

    logger.debug(
        "recompute_rolling_stats_post_trade: team=%s trade_date=%s excluded %d rows "
        "for player_ids=%s",
        team, trade_date_ts.date(), n_excluded, player_ids_traded,
    )

    # Recompute rolling aggregates if the DataFrame has a rolling_window column
    # indicating it is a pre-aggregated rolling stats table.
    # For per-game granularity, the caller is responsible for re-rolling.
    # We log an advisory here.
    if "rolling_window" in df.columns:
        logger.info(
            "recompute_rolling_stats_post_trade: stats_df appears to be pre-aggregated "
            "(has rolling_window column). Caller should re-aggregate after this call."
        )

    return df
