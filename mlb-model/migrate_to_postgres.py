#!/usr/bin/env python3
"""
Migration: SQLite -> PostgreSQL

Usage: python migrate_to_postgres.py \\
    --source sqlite:///mlb_model.db \\
    --target postgresql://user:pass@localhost/mlb_model
"""
import argparse, sys, logging
import pandas as pd
from sqlalchemy import create_engine, inspect, text

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def get_all_table_names(engine) -> list:
    """Return sorted list of all table names in the database."""
    inspector = inspect(engine)
    return sorted(inspector.get_table_names())


def migrate_table(source_engine, target_engine, table_name: str) -> int:
    """
    Read an entire table from source and append it to target.

    Returns the number of rows migrated.
    """
    logger.info(f"  Migrating table: {table_name}")
    df = pd.read_sql_table(table_name, source_engine)
    row_count = len(df)
    if row_count == 0:
        logger.info(f"    {table_name}: 0 rows (empty table, creating schema only)")
        # Write empty df to create table structure
        df.head(0).to_sql(table_name, target_engine, if_exists='append', index=False)
    else:
        # Write in chunks to avoid memory issues on large tables
        chunk_size = 5_000
        for start in range(0, row_count, chunk_size):
            chunk = df.iloc[start:start + chunk_size]
            chunk.to_sql(table_name, target_engine, if_exists='append', index=False)
        logger.info(f"    {table_name}: {row_count:,} rows migrated")
    return row_count


def verify_counts(source_engine, target_engine, table_name: str) -> bool:
    """
    Assert that row counts match between source and target.
    Logs a warning and returns False if mismatch detected.
    """
    with source_engine.connect() as src_conn:
        src_count = src_conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar()
    with target_engine.connect() as tgt_conn:
        tgt_count = tgt_conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar()

    if src_count != tgt_count:
        logger.error(
            f"  COUNT MISMATCH for {table_name}: "
            f"source={src_count:,}  target={tgt_count:,}"
        )
        return False

    logger.info(f"  ✓ {table_name}: counts match ({src_count:,} rows)")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Migrate MLB model database from SQLite to PostgreSQL."
    )
    parser.add_argument(
        '--source',
        required=True,
        help='Source SQLAlchemy URL, e.g. sqlite:///mlb_model.db'
    )
    parser.add_argument(
        '--target',
        required=True,
        help='Target SQLAlchemy URL, e.g. postgresql://user:pass@localhost/mlb_model'
    )
    parser.add_argument(
        '--tables',
        nargs='*',
        default=None,
        help='Optional list of tables to migrate. Migrates all tables if omitted.'
    )
    args = parser.parse_args()

    # Validate URLs
    if 'sqlite' not in args.source:
        logger.warning("Source URL does not appear to be SQLite. Proceeding anyway.")
    if 'postgresql' not in args.target and 'postgres' not in args.target:
        logger.warning("Target URL does not appear to be PostgreSQL. Proceeding anyway.")

    logger.info(f"Source : {args.source}")
    logger.info(f"Target : {args.target}")

    # Create engines
    source_engine = create_engine(args.source)
    target_engine = create_engine(args.target)

    # Test connections
    try:
        with source_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Source connection OK")
    except Exception as e:
        logger.critical(f"Cannot connect to source database: {e}")
        sys.exit(1)

    try:
        with target_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Target connection OK")
    except Exception as e:
        logger.critical(f"Cannot connect to target database: {e}")
        sys.exit(1)

    # Create all tables on target using tracker schema definitions
    logger.info("Creating schema on target database...")
    try:
        from tracker.db import create_all_tables
        create_all_tables(engine=target_engine)
        logger.info("Schema creation complete")
    except ImportError:
        logger.warning("tracker.db not importable — skipping schema creation. Tables must exist on target.")
    except Exception as e:
        logger.warning(f"Schema creation encountered an error: {e}. Continuing with migration.")

    # Determine tables to migrate
    all_source_tables = get_all_table_names(source_engine)
    if args.tables:
        tables_to_migrate = [t for t in args.tables if t in all_source_tables]
        missing = [t for t in args.tables if t not in all_source_tables]
        if missing:
            logger.warning(f"Tables not found in source: {missing}")
    else:
        tables_to_migrate = all_source_tables

    if not tables_to_migrate:
        logger.warning("No tables to migrate. Exiting.")
        sys.exit(0)

    logger.info(f"Tables to migrate: {tables_to_migrate}")

    # Migrate each table
    print("\n" + "="*60)
    print("MIGRATION STARTING")
    print("="*60)

    migration_results = {}
    errors = []

    for table in tables_to_migrate:
        try:
            row_count = migrate_table(source_engine, target_engine, table)
            migration_results[table] = row_count
        except Exception as e:
            logger.error(f"  FAILED migrating {table}: {e}")
            errors.append({'table': table, 'error': str(e)})
            migration_results[table] = -1

    # Verify counts
    print("\n" + "="*60)
    print("VERIFICATION")
    print("="*60)

    verification_failures = []
    for table in tables_to_migrate:
        if migration_results.get(table, -1) < 0:
            logger.warning(f"  Skipping verification for {table} (migration failed)")
            continue
        try:
            ok = verify_counts(source_engine, target_engine, table)
            if not ok:
                verification_failures.append(table)
        except Exception as e:
            logger.error(f"  Verification error for {table}: {e}")
            verification_failures.append(table)

    # Print summary
    print("\n" + "="*60)
    print("MIGRATION SUMMARY")
    print("="*60)
    total_rows = sum(v for v in migration_results.values() if v >= 0)
    print(f"  Tables attempted : {len(tables_to_migrate)}")
    print(f"  Tables succeeded : {len(tables_to_migrate) - len(errors)}")
    print(f"  Total rows       : {total_rows:,}")
    print(f"  Migration errors : {len(errors)}")
    print(f"  Verify failures  : {len(verification_failures)}")

    if errors:
        print("\n  MIGRATION ERRORS:")
        for err in errors:
            print(f"    ✗ {err['table']}: {err['error']}")

    if verification_failures:
        print("\n  VERIFICATION FAILURES (row count mismatch):")
        for tbl in verification_failures:
            print(f"    ✗ {tbl}")

    if not errors and not verification_failures:
        print("\n  ✓ Migration complete. All counts verified.")
        print("  Next step: update DATABASE_URL in your .env file to the PostgreSQL URL.")
    else:
        print("\n  ⚠  Migration completed with errors. Review logs before switching to PostgreSQL.")
        sys.exit(1)

    print("="*60 + "\n")


if __name__ == '__main__':
    main()
