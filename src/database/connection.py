"""SQLAlchemy engine, SQLite foreign-key enforcement, and thread/process-safe init."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.engine import Connection, make_url
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_database_url, normalize_database_url
from src.database import models as _models  # noqa: F401 - register all ORM models on Base
from src.database.models import Base

_ENGINE_LOCK = threading.RLock()
_INIT_LOCK = threading.RLock()
_ENGINE_CACHE: dict[str, Engine] = {}


def _enable_sqlite_pragmas(dbapi_connection: Any, _record: Any) -> None:
    """Enforce foreign key constraints and busy wait timeout on SQLite connections."""
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=5000")
    finally:
        cursor.close()


def _is_in_memory_sqlite(database_url: str) -> bool:
    """Return True when the URL targets an ephemeral in-memory SQLite DB."""
    parsed = make_url(database_url)
    if parsed.get_backend_name() != "sqlite":
        return False
    return parsed.database in {None, "", ":memory:"}


def _normalize_engine_key(database_url: str) -> str:
    """Build a canonical cache key for file-backed SQLite or external DB URLs."""
    parsed = make_url(database_url)
    if parsed.get_backend_name() == "sqlite" and parsed.database:
        resolved = Path(parsed.database).expanduser().resolve().as_posix()
        return f"sqlite:///{resolved}"
    return database_url


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Ensure parent directory exists when using a file-backed SQLite URL."""
    parsed = make_url(database_url)
    if parsed.get_backend_name() != "sqlite":
        return
    db_name = parsed.database
    if db_name and db_name != ":memory:":
        Path(db_name).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def get_engine(database_url: str | None = None) -> Engine:
    """Return a cached, configured SQLAlchemy Engine supporting SQLite and PostgreSQL."""
    url = normalize_database_url(database_url or get_database_url())
    if _is_in_memory_sqlite(url):
        engine = create_engine(
            url, connect_args={"check_same_thread": False, "timeout": 30.0}, future=True
        )
        event.listen(engine, "connect", _enable_sqlite_pragmas)
        return engine

    cache_key = _normalize_engine_key(url)
    with _ENGINE_LOCK:
        cached = _ENGINE_CACHE.get(cache_key)
        if cached is not None:
            return cached

        _ensure_sqlite_parent_dir(url)
        backend = make_url(url).get_backend_name()
        connect_args: dict[str, Any] = {}
        engine_kwargs: dict[str, Any] = {"future": True}
        if backend == "sqlite":
            connect_args["check_same_thread"] = False
            connect_args["timeout"] = 30.0
        else:
            engine_kwargs["pool_pre_ping"] = True
        engine = create_engine(url, connect_args=connect_args, **engine_kwargs)
        if engine.dialect.name == "sqlite":
            event.listen(engine, "connect", _enable_sqlite_pragmas)
        _ENGINE_CACHE[cache_key] = engine
        return engine


def dispose_cached_engine(database_url: str | None = None) -> None:
    """Dispose and evict a cached Engine instance for the given URL."""
    url = database_url or get_database_url()
    if _is_in_memory_sqlite(url):
        return
    cache_key = _normalize_engine_key(url)
    with _ENGINE_LOCK:
        engine = _ENGINE_CACHE.pop(cache_key, None)
        if engine is not None:
            engine.dispose()


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a bound SQLAlchemy sessionmaker."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def _apply_safe_additive_migrations(
    conn: Connection, existing_tables: set[str]
) -> None:
    """Non-destructively add missing nullable columns if an existing schema is older."""
    preparer = conn.dialect.identifier_preparer
    inspector = inspect(conn)
    for table in Base.metadata.sorted_tables:
        if table.name not in existing_tables:
            continue
        existing_cols = {c["name"] for c in inspector.get_columns(table.name)}
        for col in table.columns:
            if col.name in existing_cols:
                continue
            if not col.nullable:
                raise RuntimeError(
                    f"Existing table '{table.name}' is missing required non-nullable "
                    f"column '{col.name}'. Manual schema migration is required."
                )
            col_type_sql = col.type.compile(dialect=conn.dialect)
            q_table = preparer.quote(table.name)
            q_col = preparer.quote(col.name)
            conn.execute(text(f"ALTER TABLE {q_table} ADD COLUMN {q_col} {col_type_sql}"))


def _create_missing_tables_locked(target_engine: Engine) -> None:
    """Create only missing tables inside a serialized transaction (never unconditional DDL)."""
    if target_engine.dialect.name == "sqlite":
        with target_engine.connect() as conn:
            raw_conn = conn.connection
            cursor = raw_conn.cursor()
            # Acquire SQLite write lock before checking sqlite_master so concurrent
            # Streamlit threads or workers cannot race on CREATE TABLE.
            cursor.execute("BEGIN IMMEDIATE")
            try:
                existing = set(inspect(conn).get_table_names())
                missing_tables = [
                    tbl
                    for tbl in Base.metadata.sorted_tables
                    if tbl.name not in existing
                ]
                if missing_tables:
                    Base.metadata.create_all(
                        bind=conn, tables=missing_tables, checkfirst=True
                    )
                _apply_safe_additive_migrations(conn, existing & set(Base.metadata.tables))
                raw_conn.commit()
            except Exception:
                raw_conn.rollback()
                raise
            finally:
                cursor.close()
        return

    with target_engine.begin() as conn:
        existing = set(inspect(conn).get_table_names())
        missing_tables = [
            tbl for tbl in Base.metadata.sorted_tables if tbl.name not in existing
        ]
        if missing_tables:
            Base.metadata.create_all(
                bind=conn, tables=missing_tables, checkfirst=True
            )
        _apply_safe_additive_migrations(conn, existing & set(Base.metadata.tables))


def init_db(
    engine: Engine | None = None, database_url: str | None = None
) -> Engine:
    """Initialize missing ORM tables safely, idempotently, and concurrency-safely."""
    target_engine = engine or get_engine(database_url)
    with _INIT_LOCK:
        _create_missing_tables_locked(target_engine)
    return target_engine


@contextmanager
def get_session(
    engine: Engine | None = None, database_url: str | None = None
) -> Iterator[Session]:
    """Yield a transactional SQLAlchemy session with commit/rollback cleanup."""
    target_engine = engine or get_engine(database_url)
    factory = get_session_factory(target_engine)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
