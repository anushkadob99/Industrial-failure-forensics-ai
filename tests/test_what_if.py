"""Tests for Module L non-destructive What-If scenario simulation."""

from __future__ import annotations

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR
from src.data.synthetic_generator import generate_synthetic_sensor_data
from src.database.connection import get_session
from src.database.repository import list_sensor_readings
from src.forensics.what_if import HYPOTHETICAL_LABEL, run_what_if_simulation
from src.services import anomaly_service, investigation_service, monitoring_service


def test_what_if_recalculates_rules_and_preserves_input_df() -> None:
    """Adjusting temperature & vibration increases threshold exceedances and rule scores."""
    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=90)
    normal_df = df[df["machine_id"] == "M-104"].copy().reset_index(drop=True)
    snap_temp = normal_df["temperature"].copy()

    out = run_what_if_simulation(
        normal_df,
        adjustments={"temperature": {"delta": 30.0}, "vibration": {"delta": 3.5}},
    )
    assert out["hypothetical_label"] == HYPOTHETICAL_LABEL
    assert any("temperature" in item for item in out["assumptions"])
    assert (
        out["scenario"]["threshold_exceedance_rows"]
        > out["baseline"]["threshold_exceedance_rows"]
    )
    comp = {c["hypothesis_id"]: c for c in out["hypothesis_comparison"]}
    assert comp["H1_OVERHEATING"]["delta_score"] > 0.0
    assert comp["H2_ABNORMAL_VIBRATION"]["delta_score"] > 0.0
    pd.testing.assert_series_equal(normal_df["temperature"], snap_temp)


def test_what_if_service_does_not_mutate_db_and_runs_saved_ml_models(
    temp_db_url: str, tmp_path, monkeypatch
) -> None:
    """Service leaves SQLite sensor_readings untouched and evaluates saved ML artifacts."""
    models_dir = tmp_path / "models"
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)

    # Train and persist Isolation Forest + Random Forest in isolated tmp_path
    anomaly_service.detect_machine_anomalies(
        "M-101", database_url=temp_db_url, models_dir=models_dir
    )
    anomaly_service.train_fault_classifier_from_db(
        database_url=temp_db_url, models_dir=models_dir
    )

    with get_session(database_url=temp_db_url) as session:
        before_rows = [
            (r.id, r.timestamp, r.temperature, r.vibration, r.voltage)
            for r in list_sensor_readings(session, machine_id="M-101")
        ]

    sim = investigation_service.simulate_what_if_scenario(
        "M-101",
        adjustments={"temperature": {"delta": 25.0}, "load": {"scale": 1.2}},
        include_models=True,
        database_url=temp_db_url,
    )
    assert sim["hypothetical_label"] == HYPOTHETICAL_LABEL
    assert sim["baseline"]["ml_anomaly"] is not None
    assert sim["scenario"]["ml_anomaly"] is not None
    assert sim["baseline"]["ml_classifier"] is not None
    assert sim["scenario"]["ml_classifier"] is not None

    with get_session(database_url=temp_db_url) as session:
        after_rows = [
            (r.id, r.timestamp, r.temperature, r.vibration, r.voltage)
            for r in list_sensor_readings(session, machine_id="M-101")
        ]
    assert after_rows == before_rows

    monkeypatch.setenv("DATABASE_URL", temp_db_url)
    at = AppTest.from_file(
        str(BASE_DIR / "dashboard" / "pages" / "what_if.py"), default_timeout=15
    ).run()
    assert not at.exception
    assert any(HYPOTHETICAL_LABEL in w.value for w in at.warning)
