"""Database schema, foreign key, uniqueness, and transaction tests."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.database.connection import get_session, init_db
from src.database.models import (
    Anomaly,
    DataImport,
    GeneratedReport,
    Investigation,
    InvestigationEvidence,
    Machine,
    MaintenanceRecommendation,
    MaintenanceRecord,
    ModelRun,
    SensorReading,
)

EXPECTED_TABLES = {
    "machines",
    "data_imports",
    "sensor_readings",
    "anomalies",
    "investigations",
    "investigation_evidence",
    "maintenance_records",
    "maintenance_recommendations",
    "work_orders",
    "app_users",
    "audit_logs",
    "model_runs",
    "generated_reports",
}


def test_init_db_creates_exact_nine_tables_and_is_repeatable(
    db_engine: Engine,
) -> None:
    """All expected ORM tables exist and repeated init_db() calls succeed."""
    init_db(engine=db_engine)
    table_names = set(inspect(db_engine).get_table_names())
    assert table_names == EXPECTED_TABLES
    assert MaintenanceRecommendation.__tablename__ in table_names


def test_sqlite_foreign_keys_pragma_enabled(db_session: Session) -> None:
    """PRAGMA foreign_keys must return 1 on SQLite connections."""
    result = db_session.execute(text("PRAGMA foreign_keys")).scalar_one()
    assert result == 1


def test_invalid_foreign_key_rejected(db_session: Session) -> None:
    """Inserting a reading for an unregistered machine raises IntegrityError."""
    imp = DataImport(
        filename="bad.csv",
        source_label="uploaded_csv",
        checksum="abc123",
    )
    db_session.add(imp)
    db_session.flush()

    bad_reading = SensorReading(
        machine_id="UNKNOWN-999",
        import_id=imp.id,
        timestamp=datetime(2026, 12, 1, 8, 0, tzinfo=UTC),
        temperature=65.0,
    )
    db_session.add(bad_reading)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_multi_device_channel_preserved_and_duplicate_rejected(
    db_session: Session,
) -> None:
    """Distinct device_channel rows share timestamps; identical channel rejects."""
    machine = Machine(
        machine_id="M-100",
        name="Pump Alpha",
        machine_type="Centrifugal Pump",
    )
    imp = DataImport(
        filename="sample.csv",
        source_label="synthetic_demo",
        checksum="deadbeef",
    )
    db_session.add_all([machine, imp])
    db_session.flush()

    ts = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    r1 = SensorReading(
        machine_id="M-100",
        import_id=imp.id,
        device_channel="bearing_a",
        timestamp=ts,
        temperature=62.5,
    )
    r2 = SensorReading(
        machine_id="M-100",
        import_id=imp.id,
        device_channel="bearing_b",
        timestamp=ts,
        vibration=2.3,
    )
    db_session.add_all([r1, r2])
    db_session.commit()
    assert r1.id != r2.id

    dup = SensorReading(
        machine_id="M-100",
        import_id=imp.id,
        device_channel="bearing_a",
        timestamp=ts,
        temperature=63.0,
    )
    db_session.add(dup)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_full_relational_chain_and_session_rollback(db_engine: Engine) -> None:
    """All 9 tables link properly and failed get_session() rolls back."""
    ts = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    with get_session(engine=db_engine) as session:
        m = Machine(machine_id="M-200", name="Motor B", machine_type="Induction Motor")
        imp = DataImport(
            filename="demo.csv", source_label="synthetic_demo", checksum="hash200"
        )
        session.add_all([m, imp])
        session.flush()

        reading = SensorReading(
            machine_id="M-200", import_id=imp.id, timestamp=ts, voltage=230.0
        )
        run = ModelRun(
            machine_id="M-200",
            model_name="isolation_forest",
            model_version="1.0",
            random_seed=42,
        )
        session.add_all([reading, run])
        session.flush()

        anomaly = Anomaly(
            machine_id="M-200",
            reading_id=reading.id,
            model_run_id=run.id,
            timestamp=ts,
            anomaly_score=-0.25,
            is_anomaly=True,
            detector_version="iforest-v1",
        )
        inv = Investigation(
            machine_id="M-200",
            title="Voltage instability check",
            incident_start=ts,
            incident_end=ts,
        )
        maint = MaintenanceRecord(
            machine_id="M-200", event_date=ts, action="Checked terminal block"
        )
        session.add_all([anomaly, inv, maint])
        session.flush()

        ev = InvestigationEvidence(
            investigation_id=inv.id,
            evidence_type="anomaly",
            reading_id=reading.id,
            anomaly_id=anomaly.id,
            stance="supporting",
            description="Voltage drop preceded spike.",
        )
        rep = GeneratedReport(
            investigation_id=inv.id,
            report_type="pdf",
            file_path="reports/case_1.pdf",
        )
        session.add_all([ev, rep])

    with pytest.raises(RuntimeError), get_session(engine=db_engine) as session:
        session.add(
            Machine(
                machine_id="M-ROLLBACK",
                name="Temp",
                machine_type="Compressor",
            )
        )
        raise RuntimeError("Force rollback")

    with get_session(engine=db_engine) as session:
        assert session.query(Machine).filter_by(machine_id="M-200").one().name == "Motor B"
        assert session.query(Machine).filter_by(machine_id="M-ROLLBACK").first() is None
