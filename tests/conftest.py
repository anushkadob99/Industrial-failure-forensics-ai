"""Shared pytest fixtures using isolated temporary SQLite databases."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from src.database.connection import get_engine, get_session_factory, init_db


@pytest.fixture()
def temp_db_url(tmp_path: Path) -> str:
    """Return an isolated file-backed SQLite URL inside pytest tmp_path."""
    return f"sqlite:///{(tmp_path / 'test_forensics.db').as_posix()}"


@pytest.fixture()
def db_engine(temp_db_url: str) -> Iterator[Engine]:
    """Initialize a fresh 9-table SQLite engine for each test."""
    engine = get_engine(temp_db_url)
    init_db(engine=engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def db_session(db_engine: Engine) -> Iterator[Session]:
    """Provide a clean SQLAlchemy session bound to the temporary DB."""
    factory = get_session_factory(db_engine)
    session = factory()
    try:
        yield session
    finally:
        session.close()
