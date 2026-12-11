"""Tests for Module K sensor correlation and lagged cross-correlation analysis."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR
from src.forensics.relationships import CAUSATION_WARNING, compute_sensor_relationships
from src.services import investigation_service, monitoring_service


def test_pearson_spearman_and_known_lag_detection() -> None:
    """Verify exact lagged relationship detection and monotonic correlation methods."""
    rng = np.random.default_rng(123)
    n = 40
    t0 = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    vib = pd.Series(np.sin(np.linspace(0, 4 * np.pi, n)) + 0.05 * rng.normal(size=n))
    # Temperature lags vibration by 2 steps: vib(t - 2) -> temp(t)
    temp = vib.shift(2).bfill() * 10.0 + 50.0
    curr = 10.0 + (vib**3)  # monotonic non-linear relationship

    df = pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(minutes=i) for i in range(n)],
            "vibration": vib,
            "temperature": temp,
            "current": curr,
            "voltage": np.linspace(228.0, 232.0, n),
            "rpm": np.linspace(1480.0, 1510.0, n),
            "load": np.linspace(60.0, 80.0, n),
        }
    )

    pearson_res = compute_sensor_relationships(
        df,
        sensor_a="vibration",
        sensor_b="temperature",
        method="pearson",
        max_lag=4,
        min_samples=15,
    )
    assert pearson_res["sufficient_data"] is True
    assert pearson_res["causation_warning"] == CAUSATION_WARNING
    assert pearson_res["peak_lag"] is not None
    assert pearson_res["peak_lag"]["lag"] == 2
    assert pearson_res["peak_lag"]["correlation"] > 0.90
    assert "leads temperature" in pearson_res["peak_lag"]["interpretation"]

    spearman_res = compute_sensor_relationships(
        df,
        sensor_a="vibration",
        sensor_b="current",
        method="spearman",
        max_lag=3,
        min_samples=15,
    )
    assert spearman_res["matrix"].loc["vibration", "current"] > 0.99


def test_small_sample_and_constant_sensor_guardrails() -> None:
    """Insufficient samples trigger clear warning; constant sensors are safely excluded."""
    t0 = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    small_df = pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(minutes=i) for i in range(8)],
            "vibration": np.linspace(1.0, 3.0, 8),
            "temperature": np.linspace(55.0, 65.0, 8),
        }
    )
    small_res = compute_sensor_relationships(small_df, min_samples=15)
    assert small_res["sufficient_data"] is False
    assert small_res["matrix"].empty
    assert small_res["warning"] is not None
    assert "minimum 15" in small_res["warning"]
    assert small_res["causation_warning"] == CAUSATION_WARNING

    const_df = pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(minutes=i) for i in range(25)],
            "vibration": np.full(25, 2.5),
            "temperature": np.linspace(55.0, 75.0, 25),
        }
    )
    const_res = compute_sensor_relationships(const_df, min_samples=15)
    assert const_res["sufficient_data"] is True
    assert pd.isna(const_res["matrix"].loc["vibration", "temperature"])
    assert const_res["warning"] is not None
    assert "zero-variance" in const_res["warning"]


def test_analyze_case_relationships_service_and_ui(
    temp_db_url: str, monkeypatch
) -> None:
    """Service loads case window cleanly and Investigations UI displays relationship panel."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    mon = monitoring_service.get_monitoring_payload("M-101", database_url=temp_db_url)
    start_ts = mon["readings_df"]["timestamp"].min().to_pydatetime()
    end_ts = mon["readings_df"]["timestamp"].max().to_pydatetime()

    case = investigation_service.create_case(
        machine_id="M-101",
        title="Relationship Window Check",
        incident_start=start_ts,
        incident_end=end_ts,
        observed_symptoms="Vibration and temperature drift",
        database_url=temp_db_url,
    )
    res = investigation_service.analyze_case_relationships(
        case["id"],
        sensor_a="vibration",
        sensor_b="temperature",
        method="pearson",
        max_lag=5,
        database_url=temp_db_url,
    )
    assert res["sufficient_data"] is True
    assert not res["matrix"].empty
    assert len(res["lag_results"]) == 11
    assert res["causation_warning"] == CAUSATION_WARNING

    monkeypatch.setenv("DATABASE_URL", temp_db_url)
    at = AppTest.from_file(
        str(BASE_DIR / "dashboard" / "pages" / "investigations.py"), default_timeout=15
    )
    at.run()
    assert not at.exception
    assert any("Correlation" in s.value for s in at.subheader)
    assert any("do NOT prove physical causation" in w.value for w in at.warning)
