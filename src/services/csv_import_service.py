"""CSV validation, duplicate prevention, preview, and import orchestration."""

from __future__ import annotations

import hashlib
import io
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from pandas.errors import EmptyDataError, ParserError
from sqlalchemy.exc import SQLAlchemyError

from src.config import SENSOR_COLUMNS
from src.data.synthetic_generator import default_sensor_config
from src.database import repository as repo
from src.database.connection import get_session, init_db
from src.utils.freshness import assess_data_quality
from src.utils.validators import CsvValidationResult, validate_sensor_dataframe


class CsvImportServiceError(Exception):
    """Raised when CSV decoding, parsing, or import persistence fails."""


def parse_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Decode uploaded CSV bytes into a DataFrame safely."""
    if not raw_bytes:
        raise CsvImportServiceError("Uploaded CSV file is empty.")
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise CsvImportServiceError(
                "Unable to decode CSV file as UTF-8 or Latin-1."
            ) from exc

    try:
        return pd.read_csv(io.StringIO(text))
    except (EmptyDataError, ParserError, ValueError) as exc:
        raise CsvImportServiceError(f"Malformed CSV file: {exc}") from exc


def validate_csv_bytes(
    raw_bytes: bytes,
    *,
    column_mapping: dict[str, str] | None = None,
    database_url: str | None = None,
) -> CsvValidationResult:
    """Validate uploaded CSV bytes against registered machines and sensor rules."""
    df = parse_csv_bytes(raw_bytes)
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machines = repo.list_machines(session)
            registered_ids = {m.machine_id for m in machines}
            machine_configs: dict[str, dict[str, Any]] = {
                m.machine_id: m.sensor_config_json
                for m in machines
                if isinstance(m.sensor_config_json, dict)
            }
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise CsvImportServiceError(
            f"Unable to load registered machine configurations: {exc}"
        ) from exc

    return validate_sensor_dataframe(
        df,
        column_mapping=column_mapping,
        registered_machine_ids=registered_ids,
        machine_configs=machine_configs,
    )


def _normalize_utc(ts: datetime) -> datetime:
    """Ensure a Python datetime is timezone-aware UTC."""
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


def _partition_duplicates(
    accepted_df: pd.DataFrame,
    existing_keys: set[tuple[str, str, datetime]],
) -> tuple[pd.DataFrame, int, int]:
    """Separate unique rows from in-file and DB duplicate keys."""
    seen_keys: set[tuple[str, str, datetime]] = set(existing_keys)
    keep_mask: list[bool] = []
    in_file_dups = 0
    db_dups = 0

    for _, row in accepted_df.iterrows():
        key = (
            str(row["machine_id"]),
            str(row.get("device_channel", "default")),
            _normalize_utc(row["timestamp_utc"].to_pydatetime()),
        )
        if key in existing_keys:
            db_dups += 1
            keep_mask.append(False)
        elif key in seen_keys:
            in_file_dups += 1
            keep_mask.append(False)
        else:
            seen_keys.add(key)
            keep_mask.append(True)

    return accepted_df[keep_mask].copy(), db_dups, in_file_dups


def preview_csv_import(
    raw_bytes: bytes,
    *,
    filename: str,
    column_mapping: dict[str, str] | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Preview CSV validation and duplicate status without writing to SQLite."""
    raw_df = parse_csv_bytes(raw_bytes)
    source_columns = [str(c).strip() for c in raw_df.columns]
    checksum = hashlib.sha256(raw_bytes).hexdigest()
    validation = validate_csv_bytes(
        raw_bytes,
        column_mapping=column_mapping,
        database_url=database_url,
    )

    existing_import = None
    db_dups = 0
    in_file_dups = 0
    if validation.is_valid_schema and validation.accepted_rows > 0:
        accepted_df = validation.validated_df[
            validation.validated_df["is_accepted"]
        ].copy()
        machine_ids = accepted_df["machine_id"].unique().tolist()
        try:
            init_db(database_url=database_url)
            with get_session(database_url=database_url) as session:
                existing_import = repo.get_data_import_by_checksum(session, checksum)
                existing_keys = repo.find_existing_reading_keys(session, machine_ids)
        except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
            raise CsvImportServiceError(
                f"Unable to check duplicate ingestion state: {exc}"
            ) from exc
        _, db_dups, in_file_dups = _partition_duplicates(accepted_df, existing_keys)
    else:
        try:
            init_db(database_url=database_url)
            with get_session(database_url=database_url) as session:
                existing_import = repo.get_data_import_by_checksum(session, checksum)
        except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
            raise CsvImportServiceError(
                f"Unable to check file checksum history: {exc}"
            ) from exc

    quality_report = (
        assess_data_quality(validation.validated_df)
        if validation.is_valid_schema
        else assess_data_quality(pd.DataFrame())
    )

    return {
        "filename": filename,
        "checksum": checksum,
        "source_columns": source_columns,
        "column_mapping": column_mapping or {},
        "validation": validation,
        "quality_report": quality_report,
        "is_duplicate_file": existing_import is not None,
        "duplicate_import_id": existing_import.id if existing_import else None,
        "duplicate_rows_in_db": db_dups,
        "duplicate_rows_in_file": in_file_dups,
        "duplicate_rows": db_dups + in_file_dups,
        "total_rows": validation.total_rows,
        "accepted_rows": validation.accepted_rows,
        "flagged_rows": validation.flagged_rows,
        "rejected_rows": validation.rejected_rows,
        "unregistered_machines": validation.unregistered_machines,
        "row_issues": validation.row_issues,
        "preview_df": validation.validated_df.head(50),
    }


def _optional_float(value: Any) -> float | None:
    """Convert non-null pandas numeric cell to Python float or None."""
    if pd.isna(value):
        return None
    return float(value)


def confirm_csv_import(
    raw_bytes: bytes,
    *,
    filename: str,
    column_mapping: dict[str, str] | None = None,
    register_missing_machines: bool = False,
    source_label: str = "uploaded_csv",
    database_url: str | None = None,
) -> dict[str, Any]:
    """Validate, deduplicate, and persist an approved CSV upload."""
    checksum = hashlib.sha256(raw_bytes).hexdigest()
    validation = validate_csv_bytes(
        raw_bytes,
        column_mapping=column_mapping,
        database_url=database_url,
    )
    if not validation.is_valid_schema:
        raise CsvImportServiceError(
            "CSV failed schema validation: " + "; ".join(validation.schema_errors)
        )
    if validation.accepted_rows == 0:
        raise CsvImportServiceError(
            "No valid or flagged rows are eligible for import."
        )
    if validation.unregistered_machines and not register_missing_machines:
        missing = ", ".join(validation.unregistered_machines)
        raise CsvImportServiceError(
            f"Unregistered machine_id(s): {missing}. "
            "Register them first or enable auto-registration."
        )

    accepted_df = validation.validated_df[
        validation.validated_df["is_accepted"]
    ].copy()

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            existing_import = repo.get_data_import_by_checksum(session, checksum)
            if existing_import is not None:
                raise CsvImportServiceError(
                    f"Duplicate CSV file detected: checksum matches Import "
                    f"#{existing_import.id} ('{existing_import.filename}')."
                )

            machines_registered = 0
            if register_missing_machines:
                cfg = default_sensor_config()
                for m_id in validation.unregistered_machines:
                    if repo.get_machine(session, m_id) is None:
                        repo.create_machine(
                            session,
                            machine_id=m_id,
                            name=f"Uploaded Unit {m_id}",
                            machine_type="Unspecified",
                            sensor_config_json=cfg,
                            notes="Auto-registered during CSV import confirmation.",
                            enabled=True,
                        )
                        machines_registered += 1

            machine_ids = accepted_df["machine_id"].unique().tolist()
            existing_keys = repo.find_existing_reading_keys(session, machine_ids)
            unique_df, db_dups, in_file_dups = _partition_duplicates(
                accepted_df, existing_keys
            )
            duplicate_rows_skipped = db_dups + in_file_dups
            if unique_df.empty:
                raise CsvImportServiceError(
                    "All accepted rows already exist for the same "
                    "(machine_id, device_channel, timestamp); 0 new rows inserted."
                )

            imp = repo.create_data_import(
                session,
                filename=filename,
                source_label=source_label,
                checksum=checksum,
                total_rows=validation.total_rows,
                accepted_rows=len(unique_df),
                flagged_rows=int((unique_df["quality_flag"] == "flagged").sum()),
                rejected_rows=validation.rejected_rows + duplicate_rows_skipped,
            )

            rows_to_insert: list[dict[str, Any]] = []
            for _, row in unique_df.iterrows():
                ts_val = _normalize_utc(row["timestamp_utc"].to_pydatetime())
                failure_val = row.get("failure_label")
                failure_label = (
                    None
                    if failure_val is None or pd.isna(failure_val)
                    else str(failure_val).strip() or None
                )
                payload: dict[str, Any] = {
                    "machine_id": str(row["machine_id"]),
                    "import_id": imp.id,
                    "device_channel": str(row.get("device_channel", "default")),
                    "timestamp": ts_val,
                    "failure_label": failure_label,
                    "is_imputed": False,
                    "quality_flag": str(row["quality_flag"]),
                    "quality_reason": row["quality_reason"],
                }
                for sensor in SENSOR_COLUMNS:
                    payload[sensor] = (
                        _optional_float(row[sensor])
                        if sensor in unique_df.columns
                        else None
                    )
                rows_to_insert.append(payload)

            repo.bulk_create_sensor_readings(session, rows_to_insert)

            return {
                "import_id": imp.id,
                "filename": filename,
                "source_label": source_label,
                "checksum": checksum,
                "total_rows": validation.total_rows,
                "accepted_rows": len(unique_df),
                "flagged_rows": int((unique_df["quality_flag"] == "flagged").sum()),
                "rejected_rows": validation.rejected_rows,
                "duplicate_rows_skipped": duplicate_rows_skipped,
                "inserted_rows": len(rows_to_insert),
                "machines_registered": machines_registered,
            }
    except CsvImportServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise CsvImportServiceError(f"Failed to import CSV data: {exc}") from exc


def get_import_history(database_url: str | None = None) -> list[dict[str, Any]]:
    """Return audit records of previous CSV and synthetic imports."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            imports = repo.list_data_imports(session)
            return [
                {
                    "import_id": imp.id,
                    "filename": imp.filename,
                    "source_label": imp.source_label,
                    "total_rows": imp.total_rows,
                    "accepted_rows": imp.accepted_rows,
                    "flagged_rows": imp.flagged_rows,
                    "rejected_rows": imp.rejected_rows,
                    "imported_at": imp.imported_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "checksum": imp.checksum[:12],
                }
                for imp in imports
            ]
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise CsvImportServiceError(f"Failed to load import history: {exc}") from exc
