"""Tests for CSV preview-before-commit and confirmed import summary (Issue #8)."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from src.database import repository as repo
from src.services import csv_import_service
from src.services.csv_import_service import CsvImportServiceError


def test_preview_performs_no_database_writes(
    db_session: Session, temp_db_url: str
) -> None:
    """Preview step validates rows and calculates summary without DB writes."""
    csv_bytes = (
        b"timestamp,machine_id,temperature,vibration\n"
        b"2026-12-01 08:00:00,M-101,62.0,2.1\n"
        b"2026-12-01 08:05:00,M-101,410.0,2.2\n"
        b"bad-ts,M-101,60.0,2.0\n"
    )

    preview = csv_import_service.preview_csv_import(
        csv_bytes, filename="upload.csv", database_url=temp_db_url
    )
    assert preview["total_rows"] == 3
    assert preview["accepted_rows"] == 2
    assert preview["flagged_rows"] == 1
    assert preview["rejected_rows"] == 1
    assert preview["unregistered_machines"] == ["M-101"]

    assert repo.list_machines(db_session) == []
    assert repo.list_data_imports(db_session) == []
    assert repo.count_sensor_readings(db_session) == 0


def test_confirm_import_writes_accepted_and_flagged_rows(
    db_session: Session, temp_db_url: str
) -> None:
    """Confirm writes valid/flagged rows, skips rejected, and records summary."""
    csv_bytes = (
        b"timestamp,machine_id,temperature,vibration\n"
        b"2026-12-01 08:00:00,M-501,62.0,2.1\n"
        b"2026-12-01 08:05:00,M-501,410.0,2.2\n"
        b"bad-ts,M-501,60.0,2.0\n"
    )

    with pytest.raises(CsvImportServiceError, match="Unregistered"):
        csv_import_service.confirm_csv_import(
            csv_bytes,
            filename="upload.csv",
            register_missing_machines=False,
            database_url=temp_db_url,
        )

    summary = csv_import_service.confirm_csv_import(
        csv_bytes,
        filename="upload.csv",
        register_missing_machines=True,
        database_url=temp_db_url,
    )
    assert summary["source_label"] == "uploaded_csv"
    assert summary["total_rows"] == 3
    assert summary["accepted_rows"] == 2
    assert summary["flagged_rows"] == 1
    assert summary["rejected_rows"] == 1
    assert summary["inserted_rows"] == 2
    assert summary["machines_registered"] == 1

    readings = repo.list_sensor_readings(db_session, machine_id="M-501")
    assert len(readings) == 2
    assert [r.quality_flag for r in readings] == ["ok", "flagged"]

    history = csv_import_service.get_import_history(database_url=temp_db_url)
    assert len(history) == 1
    assert history[0]["filename"] == "upload.csv"
