"""Tests for CSV column, type, timestamp, and range validation (Issue #7)."""

from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from src.database import repository as repo
from src.services.csv_import_service import CsvImportServiceError, validate_csv_bytes
from src.utils.validators import validate_sensor_dataframe


def test_valid_csv_dataframe_passes() -> None:
    """Valid CSV with registered machines passes with zero flags/rejections."""
    df = pd.DataFrame(
        {
            "timestamp": ["2026-12-01 08:00:00", "2026-12-01 08:05:00"],
            "machine_id": ["M-101", "M-101"],
            "temperature": [61.2, 62.0],
            "vibration": [2.1, 2.2],
        }
    )
    res = validate_sensor_dataframe(df, registered_machine_ids={"M-101"})
    assert res.is_valid_schema is True
    assert res.total_rows == 2
    assert res.accepted_rows == 2
    assert res.flagged_rows == 0
    assert res.rejected_rows == 0
    assert res.unregistered_machines == []


def test_missing_required_columns_and_empty_df() -> None:
    """Missing timestamp/machine_id or sensor columns fails schema check."""
    missing_ts = pd.DataFrame({"machine_id": ["M-101"], "temperature": [60.0]})
    res1 = validate_sensor_dataframe(missing_ts)
    assert res1.is_valid_schema is False
    assert any("timestamp" in err for err in res1.schema_errors)

    no_sensors = pd.DataFrame(
        {"timestamp": ["2026-12-01 08:00:00"], "machine_id": ["M-101"]}
    )
    res2 = validate_sensor_dataframe(no_sensors)
    assert res2.is_valid_schema is False
    assert any("at least one sensor column" in err for err in res2.schema_errors)

    empty_df = pd.DataFrame(columns=["timestamp", "machine_id", "temperature"])
    res3 = validate_sensor_dataframe(empty_df)
    assert res3.is_valid_schema is False


def test_bad_timestamp_nan_sensors_and_out_of_range_flagging() -> None:
    """Bad rows get rejected with reasons; out-of-range rows are flagged, not dropped."""
    df = pd.DataFrame(
        {
            "timestamp": [
                "not-a-date",
                "2026-12-01 08:05:00",
                "2026-12-01 08:10:00",
            ],
            "machine_id": ["M-101", "M-101", "M-999"],
            "temperature": [60.0, None, 420.0],
            "vibration": [2.0, "bad_num", 2.1],
        }
    )
    res = validate_sensor_dataframe(df, registered_machine_ids={"M-101"})
    assert res.is_valid_schema is True
    assert res.total_rows == 3
    assert res.rejected_rows == 2
    assert res.flagged_rows == 1
    assert res.accepted_rows == 1
    assert res.unregistered_machines == ["M-999"]

    # Out-of-range row is preserved and flagged, never silently deleted
    flagged_row = res.validated_df.iloc[2]
    assert flagged_row["quality_flag"] == "flagged"
    assert "outside illustrative range" in flagged_row["quality_reason"]
    assert flagged_row["temperature"] == 420.0


def test_column_mapping_and_validate_csv_bytes(
    db_session: Session, temp_db_url: str
) -> None:
    """Column mapping normalizes names and validate_csv_bytes checks DB machines."""
    repo.create_machine(
        db_session, machine_id="M-101", name="Pump", machine_type="Pump"
    )
    csv_text = "ts,unit_id,temp_c\n2026-12-01 08:00:00,M-101,64.5\n"
    res = validate_csv_bytes(
        csv_text.encode("utf-8"),
        column_mapping={"ts": "timestamp", "unit_id": "machine_id", "temp_c": "temperature"},
        database_url=temp_db_url,
    )
    assert res.is_valid_schema is True
    assert res.accepted_rows == 1
    assert res.unregistered_machines == []

    with pytest.raises(CsvImportServiceError):
        validate_csv_bytes(b"", database_url=temp_db_url)
