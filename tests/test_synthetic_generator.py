"""Tests for deterministic synthetic sensor generator and idempotent DB seeder."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from src.config import DOCS_DIR, FAULT_CLASSES, REQUIRED_CSV_COLUMNS, SENSOR_COLUMNS
from src.data.sample_data import seed_demo_data
from src.data.synthetic_generator import (
    DEMO_MACHINES,
    SYNTHETIC_SOURCE_LABEL,
    export_sample_csv,
    generate_synthetic_sensor_data,
)
from src.database import repository as repo


def test_same_seed_produces_identical_output() -> None:
    """Identical seeds must produce identical DataFrames."""
    df_a = generate_synthetic_sensor_data(seed=42, periods_per_machine=60)
    df_b = generate_synthetic_sensor_data(seed=42, periods_per_machine=60)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_different_seeds_produce_different_values() -> None:
    """Different seeds should change randomized noise values."""
    df_a = generate_synthetic_sensor_data(seed=42, periods_per_machine=60)
    df_b = generate_synthetic_sensor_data(seed=99, periods_per_machine=60)
    assert not df_a["temperature"].equals(df_b["temperature"])


def test_columns_timestamps_and_machine_ids() -> None:
    """Required columns, chronological timestamps, and valid machine IDs exist."""
    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=60)
    expected_cols = set(REQUIRED_CSV_COLUMNS) | set(SENSOR_COLUMNS) | {"failure_label"}
    assert set(df.columns) == expected_cols
    assert set(df["machine_id"].unique()) == {m.machine_id for m in DEMO_MACHINES}

    parsed_ts = pd.to_datetime(df["timestamp"], utc=True)
    assert parsed_ts.isna().sum() == 0
    for _, grp in df.assign(ts=parsed_ts).groupby("machine_id"):
        assert grp["ts"].is_monotonic_increasing


def test_fault_scenarios_are_distinguishable() -> None:
    """Normal and abnormal scenarios show expected time-correlated patterns."""
    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=180)
    assert set(df["failure_label"].unique()) == set(FAULT_CLASSES)

    normal = df[df["failure_label"] == "normal"]
    overheat = df[df["failure_label"] == "overheating"]
    vib = df[df["failure_label"] == "abnormal_vibration"]
    volt = df[df["failure_label"] == "voltage_instability"]

    assert overheat["temperature"].mean() > normal["temperature"].mean() + 15.0
    assert vib["vibration"].mean() > normal["vibration"].mean() + 2.0
    assert volt["voltage"].std() > normal["voltage"].std() * 2.0


def test_seed_demo_data_is_idempotent_and_tagged_synthetic(
    db_session: Session,
) -> None:
    """Seeding tags synthetic provenance and never duplicates on re-run."""
    first = seed_demo_data(db_session, seed=42, periods_per_machine=40)
    assert first["already_seeded"] is False
    assert first["machines_created"] == len(DEMO_MACHINES)
    assert first["readings_inserted"] == len(DEMO_MACHINES) * 40
    assert first["source_label"] == SYNTHETIC_SOURCE_LABEL

    second = seed_demo_data(db_session, seed=42, periods_per_machine=40)
    assert second["already_seeded"] is True
    assert second["machines_created"] == 0
    assert second["readings_inserted"] == 0
    assert repo.count_sensor_readings(db_session) == len(DEMO_MACHINES) * 40


def test_invalid_generator_args_raise_value_error() -> None:
    """Reject tiny periods or non-positive frequency."""
    with pytest.raises(ValueError):
        generate_synthetic_sensor_data(periods_per_machine=5)
    with pytest.raises(ValueError):
        generate_synthetic_sensor_data(freq_minutes=0)


def test_sample_csv_exists_and_loads_cleanly(tmp_path: Path) -> None:
    """Committed docs/sample_sensor_data.csv and helper export are valid."""
    exported = export_sample_csv(tmp_path / "sample.csv", periods_per_machine=30)
    assert exported.exists()

    repo_sample = DOCS_DIR / "sample_sensor_data.csv"
    assert repo_sample.exists()
    loaded = pd.read_csv(repo_sample)
    assert len(loaded) >= 100
    assert set(REQUIRED_CSV_COLUMNS).issubset(loaded.columns)
