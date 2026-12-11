"""CSV validation and import orchestration service."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd
from pandas.errors import EmptyDataError, ParserError
from sqlalchemy.exc import SQLAlchemyError

from src.database import repository as repo
from src.database.connection import get_session, init_db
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
