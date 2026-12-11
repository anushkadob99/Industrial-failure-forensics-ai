"""Tests for SHA-256 duplicate file blocking and key deduplication (Issue #9)."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from src.database import repository as repo
from src.services import csv_import_service
from src.services.csv_import_service import CsvImportServiceError


def test_duplicate_file_checksum_blocked_cleanly(
    db_session: Session, temp_db_url: str
) -> None:
    """Re-uploading an identical CSV is flagged in preview and blocked on confirm."""
    csv_bytes = (
        b"timestamp,machine_id,temperature\n"
        b"2026-12-01 08:00:00,M-600,61.0\n"
        b"2026-12-01 08:05:00,M-600,62.0\n"
    )

    first = csv_import_service.confirm_csv_import(
        csv_bytes,
        filename="batch1.csv",
        register_missing_machines=True,
        database_url=temp_db_url,
    )
    assert first["inserted_rows"] == 2

    preview_dup = csv_import_service.preview_csv_import(
        csv_bytes, filename="batch1_copy.csv", database_url=temp_db_url
    )
    assert preview_dup["is_duplicate_file"] is True
    assert preview_dup["duplicate_rows_in_db"] == 2

    with pytest.raises(CsvImportServiceError, match="Duplicate CSV file"):
        csv_import_service.confirm_csv_import(
            csv_bytes,
            filename="batch1_copy.csv",
            register_missing_machines=True,
            database_url=temp_db_url,
        )
    assert repo.count_sensor_readings(db_session, machine_id="M-600") == 2


def test_overlapping_rows_and_in_file_duplicates_skipped_with_summary(
    db_session: Session, temp_db_url: str
) -> None:
    """Overlapping timestamps skip duplicates while inserting genuine new rows."""
    csv_a = (
        b"timestamp,machine_id,temperature\n"
        b"2026-12-01 08:00:00,M-601,60.0\n"
        b"2026-12-01 08:05:00,M-601,61.0\n"
    )
    csv_import_service.confirm_csv_import(
        csv_a,
        filename="a.csv",
        register_missing_machines=True,
        database_url=temp_db_url,
    )

    csv_b = (
        b"timestamp,machine_id,temperature\n"
        b"2026-12-01 08:05:00,M-601,61.0\n"
        b"2026-12-01 08:10:00,M-601,62.0\n"
        b"2026-12-01 08:10:00,M-601,62.5\n"
    )
    summary_b = csv_import_service.confirm_csv_import(
        csv_b,
        filename="b.csv",
        register_missing_machines=True,
        database_url=temp_db_url,
    )
    assert summary_b["inserted_rows"] == 1
    assert summary_b["duplicate_rows_skipped"] == 2
    assert repo.count_sensor_readings(db_session, machine_id="M-601") == 3


def test_multi_device_channel_same_timestamp_preserved(
    db_session: Session, temp_db_url: str
) -> None:
    """Distinct device_channel values sharing a timestamp are both preserved."""
    csv_multi = (
        b"timestamp,machine_id,device_channel,temperature,vibration\n"
        b"2026-12-01 08:00:00,M-602,bearing_front,62.0,2.1\n"
        b"2026-12-01 08:00:00,M-602,bearing_rear,64.5,2.4\n"
    )

    summary = csv_import_service.confirm_csv_import(
        csv_multi,
        filename="multi_channel.csv",
        register_missing_machines=True,
        database_url=temp_db_url,
    )
    assert summary["inserted_rows"] == 2
    assert summary["duplicate_rows_skipped"] == 0
    readings = repo.list_sensor_readings(db_session, machine_id="M-602")
    assert len(readings) == 2
    assert {r.device_channel for r in readings} == {"bearing_front", "bearing_rear"}
