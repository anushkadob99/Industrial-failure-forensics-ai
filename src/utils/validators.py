"""CSV schema, type, timestamp, and illustrative sensor range validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.config import (
    ILLUSTRATIVE_SENSOR_RANGES,
    REQUIRED_CSV_COLUMNS,
    SENSOR_COLUMNS,
)


@dataclass
class CsvValidationResult:
    """Structured validation outcome preserving row-level audit details."""

    is_valid_schema: bool
    schema_errors: list[str] = field(default_factory=list)
    validated_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    row_issues: list[dict[str, Any]] = field(default_factory=list)
    unregistered_machines: list[str] = field(default_factory=list)
    available_sensors: list[str] = field(default_factory=list)
    total_rows: int = 0
    accepted_rows: int = 0
    flagged_rows: int = 0
    rejected_rows: int = 0


def _get_bounds(
    sensor: str,
    machine_cfg: dict[str, Any] | None,
) -> tuple[float, float]:
    """Return plausible (min, max) bounds for a sensor from machine config or defaults."""
    if machine_cfg and sensor in machine_cfg and isinstance(machine_cfg[sensor], dict):
        entry = machine_cfg[sensor]
        p_min = entry.get("plausible_min")
        p_max = entry.get("plausible_max")
        if p_min is not None and p_max is not None:
            return float(p_min), float(p_max)
    spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
    return spec.plausible_min, spec.plausible_max


def validate_sensor_dataframe(
    df: pd.DataFrame,
    *,
    column_mapping: dict[str, str] | None = None,
    registered_machine_ids: set[str] | None = None,
    machine_configs: dict[str, dict[str, Any]] | None = None,
) -> CsvValidationResult:
    """Validate an uploaded sensor DataFrame against the CSV data contract.

    Out-of-range sensor values are flagged with row-level reasons for engineer
    review rather than silently deleted.
    """
    working = df.copy()
    if column_mapping:
        working = working.rename(columns=column_mapping)
    working.columns = [str(c).strip() for c in working.columns]

    schema_errors: list[str] = []
    missing_req = [c for c in REQUIRED_CSV_COLUMNS if c not in working.columns]
    if missing_req:
        schema_errors.append(
            f"Missing required column(s): {', '.join(missing_req)}."
        )

    present_sensors = [c for c in SENSOR_COLUMNS if c in working.columns]
    if not present_sensors:
        schema_errors.append(
            "CSV must include at least one sensor column from: "
            + ", ".join(SENSOR_COLUMNS)
            + "."
        )

    if len(working) == 0:
        schema_errors.append("CSV file contains zero data rows.")

    if schema_errors:
        return CsvValidationResult(
            is_valid_schema=False,
            schema_errors=schema_errors,
            available_sensors=present_sensors,
            total_rows=len(working),
        )

    # Parse timestamps consistently to UTC
    parsed_ts = pd.to_datetime(working["timestamp"], utc=True, errors="coerce")

    # Coerce sensor columns while detecting raw non-numeric entries
    non_numeric_mask: dict[str, pd.Series] = {}
    for sensor in present_sensors:
        raw_series = working[sensor]
        numeric_series = pd.to_numeric(raw_series, errors="coerce")
        non_empty = raw_series.notna() & (raw_series.astype(str).str.strip() != "")
        non_numeric_mask[sensor] = non_empty & numeric_series.isna()
        working[sensor] = numeric_series

    machine_configs = machine_configs or {}
    row_issues: list[dict[str, Any]] = []
    quality_flags: list[str] = []
    quality_reasons: list[str | None] = []
    is_accepted: list[bool] = []
    unregistered_set: set[str] = set()

    for pos in range(len(working)):
        row_num = pos + 1
        reasons: list[str] = []
        rejected = False

        raw_machine = working["machine_id"].iloc[pos]
        machine_id = (
            ""
            if pd.isna(raw_machine)
            else str(raw_machine).strip()
        )
        if not machine_id:
            rejected = True
            reasons.append("Missing machine_id.")
        elif (
            registered_machine_ids is not None
            and machine_id not in registered_machine_ids
        ):
            unregistered_set.add(machine_id)

        ts_val = parsed_ts.iloc[pos]
        if pd.isna(ts_val):
            rejected = True
            reasons.append("Unparseable timestamp.")

        valid_sensor_count = 0
        m_cfg = machine_configs.get(machine_id)
        for sensor in present_sensors:
            if bool(non_numeric_mask[sensor].iloc[pos]):
                reasons.append(f"Non-numeric value in '{sensor}'.")
                continue
            val = working[sensor].iloc[pos]
            if pd.notna(val):
                valid_sensor_count += 1
                p_min, p_max = _get_bounds(sensor, m_cfg)
                if float(val) < p_min or float(val) > p_max:
                    reasons.append(
                        f"'{sensor}'={float(val):.2f} outside illustrative range "
                        f"[{p_min}, {p_max}]."
                    )

        if valid_sensor_count == 0:
            rejected = True
            reasons.append("Row has no valid numeric sensor values.")

        if rejected:
            flag = "rejected"
            accepted = False
        elif reasons:
            flag = "flagged"
            accepted = True
        else:
            flag = "ok"
            accepted = True

        reason_text = "; ".join(reasons) if reasons else None
        quality_flags.append(flag)
        quality_reasons.append(reason_text)
        is_accepted.append(accepted)
        if reasons:
            row_issues.append(
                {
                    "row_number": row_num,
                    "machine_id": machine_id or "<missing>",
                    "status": flag,
                    "reasons": reason_text,
                }
            )

    working["timestamp_utc"] = parsed_ts
    working["machine_id"] = working["machine_id"].apply(
        lambda v: "" if pd.isna(v) else str(v).strip()
    )
    if "device_channel" in working.columns:
        working["device_channel"] = (
            working["device_channel"].fillna("default").astype(str).str.strip()
        )
        working.loc[working["device_channel"] == "", "device_channel"] = "default"
    else:
        working["device_channel"] = "default"

    working["quality_flag"] = quality_flags
    working["quality_reason"] = quality_reasons
    working["is_accepted"] = is_accepted

    accepted_count = sum(1 for a in is_accepted if a)
    flagged_count = sum(1 for f in quality_flags if f == "flagged")
    rejected_count = sum(1 for f in quality_flags if f == "rejected")

    return CsvValidationResult(
        is_valid_schema=True,
        schema_errors=[],
        validated_df=working,
        row_issues=row_issues,
        unregistered_machines=sorted(unregistered_set),
        available_sensors=present_sensors,
        total_rows=len(working),
        accepted_rows=accepted_count,
        flagged_rows=flagged_count,
        rejected_rows=rejected_count,
    )
