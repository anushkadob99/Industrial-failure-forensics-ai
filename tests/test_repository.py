"""Unit tests for the repository CRUD layer using isolated temporary SQLite DBs."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from src.database import repository as repo


def test_machine_crud_archive_and_delete_restrictions(
    db_session: Session,
) -> None:
    """Machines support create, lookup, update, archive, and guarded delete."""
    created = repo.create_machine(
        db_session,
        machine_id="M-100",
        name="Pump Alpha",
        machine_type="Centrifugal Pump",
        location="Line 1",
    )
    assert created.id is not None
    assert repo.get_machine(db_session, "M-100") is not None
    assert repo.get_machine(db_session, "MISSING") is None

    updated = repo.update_machine(db_session, "M-100", location="Line 2")
    assert updated.location == "Line 2"

    archived = repo.set_machine_enabled(db_session, "M-100", enabled=False)
    assert archived.enabled is False
    assert repo.list_machines(db_session, enabled_only=True) == []
    assert len(repo.list_machines(db_session)) == 1

    # Duplicate machine_id raises DuplicateRecordError and leaves session usable
    with pytest.raises(repo.DuplicateRecordError):
        repo.create_machine(
            db_session,
            machine_id="M-100",
            name="Duplicate",
            machine_type="Pump",
        )

    # Machine with no dependents deletes cleanly
    repo.delete_machine(db_session, "M-100")
    assert repo.get_machine(db_session, "M-100") is None

    with pytest.raises(repo.RecordNotFoundError):
        repo.update_machine(db_session, "M-100", name="Ghost")


def test_delete_machine_restricted_when_readings_exist(
    db_session: Session,
) -> None:
    """Deleting a machine that has sensor readings raises DeleteRestrictedError."""
    repo.create_machine(
        db_session, machine_id="M-200", name="Motor B", machine_type="Motor"
    )
    imp = repo.create_data_import(
        db_session,
        filename="seed.csv",
        source_label="synthetic_demo",
        checksum="hash-200",
        total_rows=1,
        accepted_rows=1,
    )
    ts = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    repo.bulk_create_sensor_readings(
        db_session,
        [
            {
                "machine_id": "M-200",
                "import_id": imp.id,
                "timestamp": ts,
                "temperature": 62.0,
            }
        ],
    )

    with pytest.raises(repo.DeleteRestrictedError):
        repo.delete_machine(db_session, "M-200")
    assert repo.get_machine(db_session, "M-200") is not None


def test_sensor_reading_time_window_and_duplicate_rollback(
    db_session: Session,
) -> None:
    """Time-window filtering works chronologically and duplicates roll back."""
    repo.create_machine(
        db_session, machine_id="M-300", name="Compressor C", machine_type="Compressor"
    )
    imp = repo.create_data_import(
        db_session,
        filename="window.csv",
        source_label="uploaded_csv",
        checksum="hash-300",
    )
    assert repo.get_data_import_by_checksum(db_session, "hash-300") is not None

    with pytest.raises(repo.DuplicateRecordError):
        repo.create_data_import(
            db_session,
            filename="window_dup.csv",
            source_label="uploaded_csv",
            checksum="hash-300",
        )

    base = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    rows = [
        {
            "machine_id": "M-300",
            "import_id": imp.id,
            "timestamp": base + timedelta(minutes=10 * i),
            "temperature": 60.0 + i,
        }
        for i in range(4)
    ]
    repo.bulk_create_sensor_readings(db_session, rows)
    assert repo.count_sensor_readings(db_session, machine_id="M-300") == 4
    assert repo.get_latest_reading_timestamp(db_session, machine_id="M-300") is not None

    window = repo.list_sensor_readings(
        db_session,
        machine_id="M-300",
        start_ts=base + timedelta(minutes=10),
        end_ts=base + timedelta(minutes=20),
    )
    assert [r.temperature for r in window] == [61.0, 62.0]

    # Duplicate reading in batch rolls back entire batch cleanly
    with pytest.raises(repo.DuplicateRecordError):
        repo.bulk_create_sensor_readings(
            db_session,
            [
                {
                    "machine_id": "M-300",
                    "import_id": imp.id,
                    "timestamp": base + timedelta(minutes=50),
                    "temperature": 70.0,
                },
                {
                    "machine_id": "M-300",
                    "import_id": imp.id,
                    "timestamp": base,
                    "temperature": 99.0,
                },
            ],
        )
    assert repo.count_sensor_readings(db_session, machine_id="M-300") == 4


def test_foreign_key_error_and_investigation_workflow_crud(
    db_session: Session,
) -> None:
    """Invalid foreign keys raise ForeignKeyViolationError; full case CRUD works."""
    ts = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    with pytest.raises(repo.ForeignKeyViolationError):
        repo.create_investigation(
            db_session,
            machine_id="NO-SUCH-MACHINE",
            title="Invalid",
            incident_start=ts,
            incident_end=ts,
        )

    repo.create_machine(
        db_session, machine_id="M-400", name="Turbine D", machine_type="Turbine"
    )
    imp = repo.create_data_import(
        db_session, filename="t.csv", source_label="synthetic_demo", checksum="hash-400"
    )
    readings = repo.bulk_create_sensor_readings(
        db_session,
        [
            {
                "machine_id": "M-400",
                "import_id": imp.id,
                "timestamp": ts,
                "vibration": 5.2,
            }
        ],
    )
    run = repo.create_model_run(
        db_session,
        machine_id="M-400",
        model_name="isolation_forest",
        model_version="1.0",
        random_seed=42,
    )
    anomalies = repo.bulk_create_anomalies(
        db_session,
        [
            {
                "machine_id": "M-400",
                "reading_id": readings[0].id,
                "model_run_id": run.id,
                "timestamp": ts,
                "anomaly_score": -0.35,
                "is_anomaly": True,
                "detector_version": "if-1.0",
            }
        ],
    )
    reviewed = repo.update_anomaly_review(
        db_session,
        anomalies[0].id,
        review_status="confirmed",
        reviewer_notes="Verified high vibration.",
    )
    assert reviewed.review_status == "confirmed"

    inv = repo.create_investigation(
        db_session,
        machine_id="M-400",
        title="Vibration spike investigation",
        incident_start=ts,
        incident_end=ts + timedelta(hours=1),
    )
    updated_inv = repo.update_investigation(
        db_session, inv.id, status="in_review", reviewed_by="engineer_1"
    )
    assert updated_inv.status == "in_review"

    ev = repo.add_investigation_evidence(
        db_session,
        investigation_id=inv.id,
        evidence_type="anomaly",
        anomaly_id=anomalies[0].id,
        reading_id=readings[0].id,
        description="Vibration exceeded 4.5 mm/s RMS.",
    )
    assert len(repo.list_investigation_evidence(db_session, inv.id)) == 1

    repo.create_maintenance_record(
        db_session,
        machine_id="M-400",
        event_date=ts + timedelta(hours=2),
        action="Bearing inspection",
        downtime_minutes=45.0,
    )
    assert len(repo.list_maintenance_records(db_session, machine_id="M-400")) == 1

    repo.create_generated_report(
        db_session,
        investigation_id=inv.id,
        report_type="pdf",
        file_path="reports/inv_1.pdf",
    )
    assert len(repo.list_generated_reports(db_session, investigation_id=inv.id)) == 1

    repo.delete_investigation_evidence(db_session, ev.id)
    assert repo.list_investigation_evidence(db_session, inv.id) == []

    repo.delete_investigation(db_session, inv.id)
    assert repo.get_investigation(db_session, inv.id) is None
    assert repo.list_generated_reports(db_session, investigation_id=inv.id) == []
