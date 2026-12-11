"""Tests for chronological Isolation Forest anomaly detection (Issue #12)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.synthetic_generator import generate_synthetic_sensor_data
from src.ml.anomaly_detector import (
    AnomalyDetectorError,
    run_chronological_isolation_forest,
)
from src.services import anomaly_service, monitoring_service


def test_empty_or_too_small_baseline_raises_helpful_error() -> None:
    """Empty or tiny baseline windows fail cleanly with AnomalyDetectorError."""
    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=20)
    m101 = df[df["machine_id"] == "M-101"].copy()

    with pytest.raises(AnomalyDetectorError, match="at least 15 baseline rows"):
        run_chronological_isolation_forest(m101, train_ratio=0.5, min_baseline_rows=15)

    with pytest.raises(AnomalyDetectorError, match="empty"):
        run_chronological_isolation_forest(pd.DataFrame())


def test_no_future_data_leakage_into_baseline_model() -> None:
    """Altering future eval rows must NOT change baseline scaler or model."""
    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=120)
    m101 = df[df["machine_id"] == "M-101"].copy().reset_index(drop=True)

    # Corrupt future evaluation rows dramatically
    m101_corrupted = m101.copy()
    m101_corrupted.iloc[80:, m101_corrupted.columns.get_loc("temperature")] = 999.0
    m101_corrupted.iloc[80:, m101_corrupted.columns.get_loc("vibration")] = 99.0

    out_clean = run_chronological_isolation_forest(
        m101, train_ratio=0.5, random_seed=42
    )
    out_dirty = run_chronological_isolation_forest(
        m101_corrupted, train_ratio=0.5, random_seed=42
    )

    # Scaler fitted on baseline must be identical
    assert out_clean.preprocessor.metadata() == out_dirty.preprocessor.metadata()
    # Earlier evaluation rows (before row 80 -> index 0..19 of eval_df) score identically
    np.testing.assert_allclose(
        out_clean.scored_df["anomaly_score"].iloc[:15].to_numpy(),
        out_dirty.scored_df["anomaly_score"].iloc[:15].to_numpy(),
    )


def test_deterministic_seed_and_normal_vs_fault_separation() -> None:
    """Same seed produces identical scores; fault machine scores lower than normal."""
    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=180)
    m_overheat = df[df["machine_id"] == "M-101"].copy()
    m_normal = df[df["machine_id"] == "M-104"].copy()

    res_a = run_chronological_isolation_forest(
        m_overheat, train_ratio=0.55, contamination=0.05, random_seed=42
    )
    res_b = run_chronological_isolation_forest(
        m_overheat, train_ratio=0.55, contamination=0.05, random_seed=42
    )
    np.testing.assert_allclose(
        res_a.scored_df["anomaly_score"].to_numpy(),
        res_b.scored_df["anomaly_score"].to_numpy(),
    )

    res_norm = run_chronological_isolation_forest(
        m_normal, train_ratio=0.55, contamination=0.05, random_seed=42
    )
    assert res_a.anomaly_count > res_norm.anomaly_count
    assert res_a.threshold_exceedance_count > 0


def test_anomaly_service_persists_model_run_and_review(
    temp_db_url: str, tmp_path: Path
) -> None:
    """Service saves ModelRun, persists Anomaly rows, and supports false-positive review."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    res = anomaly_service.detect_machine_anomalies(
        "M-101",
        train_ratio=0.55,
        contamination=0.05,
        random_seed=42,
        database_url=temp_db_url,
        models_dir=tmp_path / "models",
    )
    assert res["model_run_id"] >= 1
    assert res["persisted_anomalies"] == res["anomaly_count"]
    assert res["anomaly_count"] > 0
    assert Path(res["artifact_path"]).is_file()

    stored = anomaly_service.list_machine_anomalies("M-101", database_url=temp_db_url)
    assert len(stored) == res["persisted_anomalies"]

    updated = anomaly_service.review_anomaly(
        stored[0]["id"],
        review_status="false_positive",
        reviewer_notes="Startup transient",
        database_url=temp_db_url,
    )
    assert updated["review_status"] == "false_positive"
