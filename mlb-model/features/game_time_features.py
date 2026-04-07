"""
Game-time contextual features: local start time, day/night, calendar flags,
and situational context (getaway day, September, postseason).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import pytz

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Team → IANA timezone string for all 30 MLB franchises
# ---------------------------------------------------------------------------

TEAM_TIMEZONES: dict[str, str] = {
    # AL East
    "BAL": "America/New_York",
    "BOS": "America/New_York",
    "NYY": "America/New_York",
    "TBR": "America/New_York",
    "TOR": "America/Toronto",
    # AL Central
    "CHW": "America/Chicago",
    "CLE": "America/New_York",   # Cleveland is ET
    "DET": "America/Detroit",
    "KCR": "America/Chicago",
    "MIN": "America/Chicago",
    # AL West
    "HOU": "America/Chicago",
    "LAA": "America/Los_Angeles",
    "OAK": "America/Los_Angeles",
    "SEA": "America/Los_Angeles",
    "TEX": "America/Chicago",
    # NL East
    "ATL": "America/New_York",
    "MIA": "America/New_York",
    "NYM": "America/New_York",
    "PHI": "America/New_York",
    "WSH": "America/New_York",
    # NL Central
    "CHC": "America/Chicago",
    "CIN": "America/New_York",   # Cincinnati is ET
    "MIL": "America/Chicago",
    "PIT": "America/New_York",
    "STL": "America/Chicago",
    # NL West
    "ARI": "America/Phoenix",    # Arizona does not observe DST
    "COL": "America/Denver",
    "LAD": "America/Los_Angeles",
    "SDP": "America/Los_Angeles",
    "SFG": "America/Los_Angeles",
}

# Games starting before this local hour are considered day games
DAY_GAME_HOUR_CUTOFF = 17  # 5 PM local

# Weekend days (Monday=0, Sunday=6)
WEEKEND_DAYS = {4, 5, 6}  # Friday, Saturday, Sunday

# Postseason begins after September 30
POSTSEASON_MONTH_START = 10  # October


def compute_game_time_features(
    game_datetime_utc: datetime,
    home_team_timezone: str = "America/New_York",
    is_getaway_day: bool = False,
) -> dict:
    """
    Compute calendar and game-time contextual features for a game.

    The timezone can be supplied either as a raw IANA string
    (e.g. 'America/Chicago') or looked up from TEAM_TIMEZONES by passing a
    team abbreviation as home_team_timezone.

    Args:
        game_datetime_utc: Game start time in UTC (timezone-aware or naive;
            naive datetimes are assumed to be UTC).
        home_team_timezone: Either an IANA timezone string or a team
            abbreviation (e.g. 'LAD') whose timezone will be resolved via
            TEAM_TIMEZONES.  Defaults to 'America/New_York'.
        is_getaway_day: Whether this is a getaway day for the home team
            (last home game of a series before a road trip).

    Returns:
        Dict with keys:
            - is_day_game (bool): Game starts before DAY_GAME_HOUR_CUTOFF local.
            - game_hour_local (int): Local start hour (0-23).
            - is_getaway_day (bool): Passed-through getaway day flag.
            - month (int): Calendar month (1-12).
            - day_of_week (int): Day of week (Monday=0, Sunday=6).
            - is_weekend (bool): True if Friday, Saturday, or Sunday.
            - is_september (bool): True if month == 9.
            - is_postseason (bool): True if date is after September 30.
    """
    # ------------------------------------------------------------------ #
    # 1. Resolve timezone                                                   #
    # ------------------------------------------------------------------ #
    tz_str = TEAM_TIMEZONES.get(home_team_timezone, home_team_timezone)
    try:
        local_tz = pytz.timezone(tz_str)
    except pytz.exceptions.UnknownTimeZoneError:
        logger.warning(
            "compute_game_time_features: unknown timezone '%s', falling back to ET",
            tz_str,
        )
        local_tz = pytz.timezone("America/New_York")

    # ------------------------------------------------------------------ #
    # 2. Convert UTC → local time                                           #
    # ------------------------------------------------------------------ #
    if game_datetime_utc.tzinfo is None:
        # Treat naive datetime as UTC
        utc_dt = pytz.utc.localize(game_datetime_utc)
    else:
        utc_dt = game_datetime_utc.astimezone(pytz.utc)

    local_dt: datetime = utc_dt.astimezone(local_tz)

    # ------------------------------------------------------------------ #
    # 3. Derive flags                                                        #
    # ------------------------------------------------------------------ #
    game_hour_local: int = local_dt.hour
    is_day_game: bool = game_hour_local < DAY_GAME_HOUR_CUTOFF

    month: int = local_dt.month
    day_of_week: int = local_dt.weekday()  # Monday=0, Sunday=6
    is_weekend: bool = day_of_week in WEEKEND_DAYS
    is_september: bool = month == 9
    is_postseason: bool = (month >= POSTSEASON_MONTH_START) or (
        month == 9 and local_dt.day > 30  # shouldn't occur, but guard
    )

    result = {
        "is_day_game": is_day_game,
        "game_hour_local": game_hour_local,
        "is_getaway_day": bool(is_getaway_day),
        "month": month,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "is_september": is_september,
        "is_postseason": is_postseason,
    }

    logger.debug(
        "compute_game_time_features: local_dt=%s hour=%d day_game=%s month=%d "
        "dow=%d weekend=%s sep=%s postseason=%s",
        local_dt.strftime("%Y-%m-%d %H:%M %Z"),
        game_hour_local,
        is_day_game,
        month,
        day_of_week,
        is_weekend,
        is_september,
        is_postseason,
    )
    return result
