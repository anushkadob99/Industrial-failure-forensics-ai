"""Idempotent demo data seeding for synthetic industrial forensics records."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from src.config import DEFAULT_RANDOM_SEED
from src.data.synthetic_generator import (
    DEMO_MACHINES,
    SYNTHETIC_SOURCE_LABEL,
    default_sensor_config,
    generate_synthetic_sensor_data,
)
from src.database import repository as repo


def seed_demo_data(
    session: Session,
    *,
    seed: int = DEFAULT_RANDOM_SEED,
    periods_per_machine: int = 180,
) -> dict[str, Any]:
    """Seed synthetic demo machines and sensor readings idempotently.

    Every seeded import is explicitly tagged with ``source_label='synthetic_demo'``
    so synthetic records are never mixed silently with user-uploaded CSVs.
    """
    sensor_cfg = default_sensor_config()
    machines_created = 0
    for spec in DEMO_MACHINES:
        if repo.get_machine(session, spec.machine_id) is None:
            repo.create_machine(
                session,
                machine_id=spec.machine_id,
                name=spec.name,
                machine_type=spec.machine_type,
                location=spec.location,
                sensor_config_json=sensor_cfg,
                notes=spec.notes,
                enabled=True,
            )
            machines_created += 1

    df = generate_synthetic_sensor_data(
        seed=seed, periods_per_machine=periods_per_machine
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    checksum = hashlib.sha256(csv_bytes).hexdigest()

    existing_import = repo.get_data_import_by_checksum(session, checksum)
    if existing_import is not None:
        return {
            "already_seeded": True,
            "machines_created": machines_created,
            "readings_inserted": 0,
            "import_id": existing_import.id,
            "source_label": existing_import.source_label,
        }

    imp = repo.create_data_import(
        session,
        filename=f"synthetic_demo_seed_{seed}.csv",
        source_label=SYNTHETIC_SOURCE_LABEL,
        checksum=checksum,
        total_rows=len(df),
        accepted_rows=len(df),
        flagged_rows=0,
        rejected_rows=0,
    )

    parsed_ts = pd.to_datetime(df["timestamp"], utc=True)
    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        ts_val: datetime = parsed_ts.iloc[idx].to_pydatetime()
        rows.append(
            {
                "machine_id": str(row["machine_id"]),
                "import_id": imp.id,
                "device_channel": "default",
                "timestamp": ts_val,
                "temperature": float(row["temperature"]),
                "vibration": float(row["vibration"]),
                "voltage": float(row["voltage"]),
                "current": float(row["current"]),
                "rpm": float(row["rpm"]),
                "load": float(row["load"]),
                "failure_label": str(row["failure_label"]),
                "is_imputed": False,
                "quality_flag": "ok",
                "quality_reason": None,
            }
        )

    repo.bulk_create_sensor_readings(session, rows)
    return {
        "already_seeded": False,
        "machines_created": machines_created,
        "readings_inserted": len(rows),
        "import_id": imp.id,
        "source_label": SYNTHETIC_SOURCE_LABEL,
    }
