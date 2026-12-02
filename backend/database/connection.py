"""PostgreSQL connection handling.

One connection pool is shared by the LangGraph checkpointer (short-term memory)
and the long-term memory repository (repository.py).
"""

import logging

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from backend.config import Settings

logger = logging.getLogger("database")


def ensure_database_exists(settings: Settings, database: str | None = None) -> None:
    """Create the application database if it does not exist yet."""
    database = database or settings.postgres_db
    # Connect to the default 'postgres' maintenance database to run CREATE DATABASE.
    with psycopg.connect(settings.postgres_conninfo("postgres"), autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (database,)).fetchone()
        if not exists:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
            logger.info("Created database '%s'", database)


def create_pool(settings: Settings, database: str | None = None) -> ConnectionPool:
    """Create an open connection pool.

    autocommit=True, prepare_threshold=0 and dict_row are the settings
    LangGraph's PostgresSaver expects.
    """
    pool = ConnectionPool(
        conninfo=settings.postgres_conninfo(database),
        min_size=1,
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    )
    pool.open(wait=True, timeout=10)
    return pool


# The application's shared pool, set once at startup (main.py) or by the test fixtures.
_pool: ConnectionPool | None = None


def set_pool(pool: ConnectionPool) -> None:
    global _pool
    _pool = pool


def get_pool() -> ConnectionPool:
    if _pool is None:
        raise RuntimeError("Database pool not initialised; call set_pool() at startup.")
    return _pool


def create_schema(pool: ConnectionPool) -> None:
    """Create the long-term memory tables if they do not exist (safe to repeat)."""
    from backend.database.models import SCHEMA_SQL

    with pool.connection() as conn:
        # psycopg sends one statement per execute (extended protocol), so run them one by one
        for statement in SCHEMA_SQL.split(";"):
            if statement.strip():
                conn.execute(statement)