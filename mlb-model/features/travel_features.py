"""
Travel and timezone fatigue features for MLB games.

Cross-country travel, time zone changes, red-eye flights, and cumulative
road trips all contribute to measurable performance degradation.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Team → time zone offset from Eastern (hours ahead/behind ET)
# Negative = behind ET (west), Positive = ahead of ET (east)
TEAM_TIMEZONE_OFFSETS: dict[str, int] = {
    # Eastern (ET offset = 0)
    "NYY": 0, "NYM": 0, "BOS": 0, "TOR": 0, "BAL": 0,
    "PHI": 0, "ATL": 0, "MIA": 0, "WSH": 0, "PIT": 0,
    "CIN": 0,
    # Central (CT offset = -1 from ET perspective, but CT = ET-1 means teams in CT
    #          are 1 hour behind ET)
    "CHC": -1, "CHW": -1, "STL": -1, "MIL": -1, "MIN": -1,
    "KCR": -1, "HOU": -1, "TEX": -1,
    # Mountain (MT = ET-2)
    "COL": -2, "ARI": -2,
    # Pacific (PT = ET-3)
    "LAD": -3, "LAA": -3, "SFG": -3, "OAK": -3, "SEA": -3,
    "SDP": -3,
    # Cleveland / Detroit edge cases (ET)
    "CLE": 0, "DET": 0,
}

# Hour threshold for "early start" on West Coast (local time)
WEST_COAST_EARLY_HOUR = 13  # 1 PM PT or earlier is "early" for west coast teams

# Road trip day accumulation threshold for fatigue
ROAD_TRIP_FATIGUE_DAYS = 7


def _get_tz_offset(team: str) -> int:
    """Return team's timezone offset from ET (hours). 0 = Eastern."""
    return TEAM_TIMEZONE_OFFSETS.get(team.upper(), 0)


def _get_last_game_date(team: str, game_date: pd.Timestamp, schedule_df: pd.DataFrame) -> Optional[pd.Timestamp]:
    """Return the most recent game date for a team before game_date."""
    if schedule_df is None or schedule_df.empty:
        return None

    df = schedule_df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])

    team_games = df[
        ((df.get("home_team", pd.Series(dtype=str)) == team) |
         (df.get("away_team", pd.Series(dtype=str)) == team))
        & (df["game_date"] < game_date)
    ]
    if team_games.empty:
        return None
    return team_games["game_date"].max()


def _count_consecutive_road_days(
    away_team: str,
    game_date: pd.Timestamp,
    schedule_df: pd.DataFrame,
) -> int:
    """Count consecutive road days for the away team up to game_date."""
    if schedule_df is None or schedule_df.empty:
        return 0

    df = schedule_df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])

    # Away games for this team (excludes game_date itself)
    away_games = df[
        (df.get("away_team", pd.Series(dtype=str)) == away_team)
        & (df["game_date"] < game_date)
    ].sort_values("game_date", ascending=False)

    if away_games.empty:
        return 0

    # Count consecutive road games going backwards
    consecutive = 0
    prev_date = None
    for _, row in away_games.iterrows():
        gd = pd.Timestamp(row["game_date"])
        if prev_date is None:
            prev_date = gd
            consecutive += 1
        else:
            gap = (prev_date - gd).days
            if gap <= 1:  # consecutive or off day
                consecutive += 1
                prev_date = gd
            else:
                break  # road trip ended

    return consecutive


def compute_travel_features(
    home_team: str,
    away_team: str,
    game_date: str | pd.Timestamp,
    schedule_df: pd.DataFrame,
    game_hour_local: int = 19,  # default 7 PM local
) -> dict:
    """
    Compute travel and timezone fatigue features for a game.

    Args:
        home_team: Home team abbreviation (e.g., 'LAD').
        away_team: Away team abbreviation (e.g., 'NYY').
        game_date: Date of the game.
        schedule_df: DataFrame with schedule data. Expected columns:
            - game_date (date/datetime-like)
            - home_team (str)
            - away_team (str)
        game_hour_local: Local start hour in home park time zone (24h, default 19).

    Returns:
        Dict with keys:
            - timezone_diff (int): Timezone difference (away_tz - home_tz, hours).
              Positive = away team traveling east (gains hours, often fatiguing).
              Negative = away team traveling west.
            - is_west_coast_early_start (bool): Home park on West Coast and
              start time <= WEST_COAST_EARLY_HOUR local.
            - away_cumulative_road_days (int): Consecutive road days for away team.
            - is_red_eye_risk (bool): Away team crossed 2+ time zones westbound
              after a night game on the East Coast.
            - rest_days_home (int): Days since home team's last game (99 if none).
            - rest_days_away (int): Days since away team's last game (99 if none).
            - is_home_back_to_back (bool): Home team played yesterday.
            - is_away_back_to_back (bool): Away team played yesterday.
    """
    game_date_ts = pd.Timestamp(game_date)

    home_tz = _get_tz_offset(home_team)
    away_tz = _get_tz_offset(away_team)
    tz_diff = away_tz - home_tz  # positive = east travel for away team

    # West coast early start: home park is PT (offset -3) and game is early local
    is_west_coast = home_tz == -3
    is_early = game_hour_local <= WEST_COAST_EARLY_HOUR
    is_west_coast_early_start = is_west_coast and is_early

    # Road days for away team
    road_days = _count_consecutive_road_days(away_team, game_date_ts, schedule_df)

    # Red-eye risk: away team traveled westward 2+ hours and is from East Coast
    # (ET team → PT team) and the prior game was a night game
    is_red_eye_risk = (tz_diff <= -2) and (away_tz == 0)

    # Rest days for home and away teams
    last_home = _get_last_game_date(home_team, game_date_ts, schedule_df)
    last_away = _get_last_game_date(away_team, game_date_ts, schedule_df)

    rest_days_home = int((game_date_ts - last_home).days) if last_home is not None else 99
    rest_days_away = int((game_date_ts - last_away).days) if last_away is not None else 99

    is_home_b2b = rest_days_home == 1
    is_away_b2b = rest_days_away == 1

    result = {
        "timezone_diff": tz_diff,
        "is_west_coast_early_start": is_west_coast_early_start,
        "away_cumulative_road_days": road_days,
        "is_red_eye_risk": is_red_eye_risk,
        "rest_days_home": rest_days_home,
        "rest_days_away": rest_days_away,
        "is_home_back_to_back": is_home_b2b,
        "is_away_back_to_back": is_away_b2b,
    }

    logger.debug(
        "compute_travel_features: home=%s away=%s tz_diff=%d road_days=%d "
        "rest_h=%d rest_a=%d b2b_h=%s b2b_a=%s",
        home_team, away_team, tz_diff, road_days,
        rest_days_home, rest_days_away, is_home_b2b, is_away_b2b,
    )
    return result
