"""
Tracks data freshness for all pipeline data sources.
Persists last-updated timestamps to SQLite and provides staleness checks.
"""
import sys
import logging
import threading
from datetime import datetime, timedelta
from typing import Optional, Dict

import sqlalchemy as sa

sys.path.insert(0, '..')
from config import DATABASE_URL, DATA_SOURCES_REFRESH_SCHEDULE

logger = logging.getLogger(__name__)

_lock = threading.Lock()

engine = sa.create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if 'sqlite' in DATABASE_URL else {})

metadata = sa.MetaData()
freshness_table = sa.Table(
    'data_freshness', metadata,
    sa.Column('source', sa.String(64), primary_key=True),
    sa.Column('last_updated', sa.DateTime, nullable=True),
    sa.Column('last_error', sa.String(512), nullable=True),
    sa.Column('error_count', sa.Integer, default=0),
)

SCHEDULE_TO_MAX_AGE: Dict[str, timedelta] = {
    'nightly':        timedelta(hours=24),
    'post_game':      timedelta(hours=24),
    'weekly':         timedelta(days=7),
    'annual':         timedelta(days=365),
    'every_15_min':   timedelta(minutes=15),
    'every_60_min':   timedelta(minutes=60),
    'every_30_min':   timedelta(minutes=30),
    'daily_9am':      timedelta(hours=24),
    'daily_morning':  timedelta(hours=24),
}


def _ensure_table() -> None:
    try:
        metadata.create_all(engine)
    except Exception as e:
        logger.error("Failed to create data_freshness table: %s", e)


_ensure_table()


def update_freshness(source: str, error: Optional[str] = None) -> None:
    with _lock:
        try:
            with engine.begin() as conn:
                existing = conn.execute(
                    sa.select(freshness_table).where(freshness_table.c.source == source)
                ).fetchone()

                now = datetime.utcnow()

                if existing is None:
                    conn.execute(freshness_table.insert().values(
                        source=source,
                        last_updated=now if error is None else existing,
                        last_error=error,
                        error_count=1 if error else 0,
                    ))
                else:
                    update_vals = {'last_error': error}
                    if error is None:
                        update_vals['last_updated'] = now
                        update_vals['error_count'] = 0
                    else:
                        update_vals['error_count'] = (existing.error_count or 0) + 1

                    conn.execute(
                        freshness_table.update()
                        .where(freshness_table.c.source == source)
                        .values(**update_vals)
                    )
        except Exception as e:
            logger.error("Failed to update freshness for source '%s': %s", source, e)


def get_last_updated(source: str) -> Optional[datetime]:
    try:
        with engine.connect() as conn:
            row = conn.execute(
                sa.select(freshness_table.c.last_updated)
                .where(freshness_table.c.source == source)
            ).fetchone()
            return row[0] if row else None
    except Exception as e:
        logger.error("Failed to get last_updated for source '%s': %s", source, e)
        return None


def is_stale(source: str, max_age: Optional[timedelta] = None) -> bool:
    last = get_last_updated(source)
    if last is None:
        return True

    if max_age is None:
        schedule = DATA_SOURCES_REFRESH_SCHEDULE.get(source)
        max_age = SCHEDULE_TO_MAX_AGE.get(schedule, timedelta(hours=24)) if schedule else timedelta(hours=24)

    return (datetime.utcnow() - last) > max_age


def get_all_freshness() -> Dict[str, Optional[datetime]]:
    try:
        with engine.connect() as conn:
            rows = conn.execute(sa.select(freshness_table)).fetchall()
            return {row.source: row.last_updated for row in rows}
    except Exception as e:
        logger.error("Failed to get all freshness: %s", e)
        return {}


def get_staleness_report() -> Dict[str, dict]:
    report = {}
    all_sources = set(DATA_SOURCES_REFRESH_SCHEDULE.keys()) | set(get_all_freshness().keys())

    for source in all_sources:
        last = get_last_updated(source)
        schedule = DATA_SOURCES_REFRESH_SCHEDULE.get(source)
        max_age = SCHEDULE_TO_MAX_AGE.get(schedule) if schedule else None
        stale = is_stale(source, max_age)

        age_minutes = None
        if last:
            age_minutes = (datetime.utcnow() - last).total_seconds() / 60

        report[source] = {
            'last_updated': last,
            'age_minutes': round(age_minutes, 1) if age_minutes is not None else None,
            'schedule': schedule,
            'is_stale': stale,
        }

    return report


def record_error(source: str, error_message: str) -> None:
    update_freshness(source, error=error_message[:512])


def reset_freshness(source: str) -> None:
    with _lock:
        try:
            with engine.begin() as conn:
                conn.execute(
                    freshness_table.update()
                    .where(freshness_table.c.source == source)
                    .values(last_updated=None, last_error=None, error_count=0)
                )
        except Exception as e:
            logger.error("Failed to reset freshness for source '%s': %s", source, e)
