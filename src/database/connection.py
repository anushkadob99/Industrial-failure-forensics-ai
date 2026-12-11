"""SQLAlchemy engine, SQLite foreign-key enforcement, and session lifecycle."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_database_url
from src.database.models import Base


def _enable_sqlite_foreign_keys(dbapi_connection: Any, _record: Any) -> None:
    """Enforce foreign key constraints on every SQLite connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Ensure parent directory exists when using a file-backed SQLite URL."""
    parsed = make_url(database_url)
    if parsed.get_backend_name() != "sqlite":
        return
    db_name = parsed.database
    if db_name and db_name != ":memory:":
        Path(db_name).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def get_engine(database_url: str | None = None) -> Engine:
    """Create a configured SQLAlchemy Engine with SQLite FK enforcement."""
    url = database_url or get_database_url()
    _ensure_sqlite_parent_dir(url)
    connect_args: dict[str, Any] = {}
    if make_url(url).get_backend_name() == "sqlite":
        connect_args["check_same_thread"] = False
    engine = create_engine(url, connect_args=connect_args, future=True)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a bound SQLAlchemy sessionmaker."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db(
    engine: Engine | None = None, database_url: str | None = None
) -> Engine:
    """Initialize all ORM tables safely and repeatably."""
    target_engine = engine or get_engine(database_url)
    Base.metadata.create_all(bind=target_engine)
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
