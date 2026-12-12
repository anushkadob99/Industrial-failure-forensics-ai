"""Regression tests for safe, idempotent, concurrent database initialization."""

from __future__ import annotations

import concurrent.futures
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, text

from src.database import repository as repo
from src.database.connection import (
    dispose_cached_engine,
    get_engine,
    get_session,
    init_db,
)
from src.services import investigation_service, monitoring_service
from tests.test_models import EXPECTED_TABLES


def test_first_time_and_repeated_initialization(tmp_path: Path) -> None:
    """First-time init creates all 9 tables; repeated calls remain safe and cached."""
    db_path = tmp_path / "fresh.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    try:
        eng1 = init_db(database_url=db_url)
        eng2 = get_engine(database_url=db_url)
        assert eng1 is eng2
        assert set(inspect(eng1).get_table_names()) == EXPECTED_TABLES

        # Repeated init_db calls on already initialized database succeed cleanly
        for _ in range(5):
            eng_repeat = init_db(database_url=db_url)
            assert eng_repeat is eng1

        with eng1.connect() as conn:
            integrity = conn.execute(text("PRAGMA integrity_check")).scalar_one()
            assert integrity == "ok"
    finally:
        dispose_cached_engine(db_url)


def test_existing_database_tables_and_records_preserved(tmp_path: Path) -> None:
    """Re-initializing an existing populated DB never drops or wipes existing rows."""
    db_path = tmp_path / "existing.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    try:
        init_db(database_url=db_url)
        monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)
        case = investigation_service.create_case(
            machine_id="M-101",
            title="Preserve Existing Case Across Re-Init",
            incident_start=datetime(2026, 12, 1, 14, 0, tzinfo=UTC),
            incident_end=datetime(2026, 12, 1, 20, 0, tzinfo=UTC),
            observed_symptoms="Heat spike",
            database_url=db_url,
        )
        investigation_service.attach_evidence(
            case["id"],
            evidence_type="manual_note",
            stance="supporting",
            description="Existing investigator observation must survive init_db.",
            database_url=db_url,
        )

        # Dispose cached engine so init_db inspects an already-populated DB from scratch
        dispose_cached_engine(db_url)
        eng_after = init_db(database_url=db_url)
        assert set(inspect(eng_after).get_table_names()) == EXPECTED_TABLES

        with get_session(database_url=db_url) as session:
            assert len(repo.list_machines(session)) == 4
            assert repo.count_sensor_readings(session) == 720
            loaded_case = repo.get_investigation(session, case["id"])
            assert loaded_case is not None
            assert loaded_case.title == "Preserve Existing Case Across Re-Init"
            ev = repo.list_investigation_evidence(session, case["id"])
            assert len(ev) == 1
            assert "must survive init_db" in ev[0].description
    finally:
        dispose_cached_engine(db_url)


def test_concurrent_init_db_and_auto_seed_do_not_race(tmp_path: Path) -> None:
    """Concurrent threads calling init_db, separate engines, and auto-seed do not fail."""
    db_path = tmp_path / "concurrent.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            futs = [pool.submit(init_db, None, db_url) for _ in range(24)]
            for fut in futs:
                fut.result()

        # Also test separate un-cached Engine instances racing via BEGIN IMMEDIATE
        def uncached_init() -> None:
            eng = create_engine(
                db_url,
                connect_args={"check_same_thread": False, "timeout": 30.0},
                future=True,
            )
            try:
                init_db(engine=eng)
            finally:
                eng.dispose()

        db_path2 = tmp_path / "uncached_race.db"
        db_url2 = f"sqlite:///{db_path2.as_posix()}"

        def uncached_race_fresh() -> None:
            eng = create_engine(
                db_url2,
                connect_args={"check_same_thread": False, "timeout": 30.0},
                future=True,
            )
            try:
                init_db(engine=eng)
            finally:
                eng.dispose()

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            for fut in [pool.submit(uncached_race_fresh) for _ in range(16)]:
                fut.result()
            for fut in [pool.submit(uncached_init) for _ in range(8)]:
                fut.result()

        # Concurrent Streamlit startup auto-seeding must also be safe
        db_url3 = f"sqlite:///{(tmp_path / 'concurrent_seed.db').as_posix()}"
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                seed_futs = [
                    pool.submit(
                        monitoring_service.ensure_database_ready,
                        auto_seed=True,
                        database_url=db_url3,
                    )
                    for _ in range(12)
                ]
                for fut in seed_futs:
                    fut.result()

            overview = monitoring_service.get_fleet_overview(database_url=db_url3)
            assert overview["total_machines"] == 4
            assert sum(r["reading_count"] for r in overview["machine_rows"]) == 720
        finally:
            dispose_cached_engine(db_url3)
    finally:
        dispose_cached_engine(db_url)


def test_partial_schema_and_safe_additive_column_migration(tmp_path: Path) -> None:
    """Existing legacy table missing a nullable column is migrated non-destructively."""
    db_path = tmp_path / "legacy_partial.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    # Simulate an older DB containing a partial 'machines' table missing nullable 'notes'
    raw = sqlite3.connect(db_path)
    try:
        raw.execute(
            """
            CREATE TABLE machines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id VARCHAR(64) NOT NULL UNIQUE,
                name VARCHAR(120) NOT NULL,
                machine_type VARCHAR(80) NOT NULL,
                location VARCHAR(120),
                installation_date DATE,
                sensor_config_json JSON,
                enabled BOOLEAN NOT NULL DEFAULT 1,
                created_at DATETIME NOT NULL
            )
            """
        )
        raw.execute(
            """
            INSERT INTO machines (machine_id, name, machine_type, enabled, created_at)
            VALUES ('M-OLD', 'Legacy Compressor', 'Compressor', 1, '2026-01-01T00:00:00+00:00')
            """
        )
        raw.commit()
    finally:
        raw.close()

    try:
        eng = init_db(database_url=db_url)
        assert set(inspect(eng).get_table_names()) == EXPECTED_TABLES
        cols = {c["name"] for c in inspect(eng).get_columns("machines")}
        assert "notes" in cols

        with get_session(database_url=db_url) as session:
            legacy = repo.get_machine(session, "M-OLD")
            assert legacy is not None
            assert legacy.name == "Legacy Compressor"
    finally:
        dispose_cached_engine(db_url)


def test_incompatible_non_nullable_missing_column_raises_explicit_error(
    tmp_path: Path,
) -> None:
    """Missing non-nullable column refuses to wipe data and surfaces explicit error."""
    db_path = tmp_path / "incompatible.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    raw = sqlite3.connect(db_path)
    try:
        raw.execute(
            """
            CREATE TABLE machines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id VARCHAR(64) NOT NULL UNIQUE
            )
            """
        )
        raw.commit()
    finally:
        raw.close()

    try:
        with pytest.raises(RuntimeError, match="missing required non-nullable column"):
            init_db(database_url=db_url)
    finally:
        dispose_cached_engine(db_url)


def test_stale_module_hot_reload_fallback_recovers_cleanly(
    monkeypatch, tmp_path: Path
) -> None:
    """App startup falls back safely if cached monitoring_service predates ensure_database_ready."""
    from streamlit.testing.v1 import AppTest

    from src.config import BASE_DIR

    db_url = f"sqlite:///{(tmp_path / 'hot_reload.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("AUTO_SEED_DEMO", "true")
    monkeypatch.delattr(monitoring_service, "ensure_database_ready", raising=False)

    try:
        app = AppTest.from_file(
            str(BASE_DIR / "dashboard" / "app.py"), default_timeout=15
        ).run()
        assert not app.exception
        assert any("Fleet Overview" in t.value for t in app.title)
        assert monitoring_service.get_fleet_overview(database_url=db_url)["total_machines"] == 4
    finally:
        dispose_cached_engine(db_url)
