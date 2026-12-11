"""Tests for time-aware Random Forest fault classifier (Issue #13)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.synthetic_generator import generate_synthetic_sensor_data
from src.database import repository as repo
from src.database.connection import get_session
from src.ml.fault_classifier import (
    FaultClassifierError,
    predict_with_confidence,
    train_time_aware_fault_classifier,
)
from src.services import anomaly_service, monitoring_service
from src.services.anomaly_service import AnomalyServiceError


def test_missing_provenance_or_labels_raises_error() -> None:
    """Training refuses datasets lacking provenance or failure labels."""
    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=180)
    with pytest.raises(FaultClassifierError, match="provenance"):
        train_time_aware_fault_classifier(df, provenance="")

    unlabelled = df.drop(columns=["failure_label"])
    with pytest.raises(FaultClassifierError, match="failure_label"):
        train_time_aware_fault_classifier(unlabelled, provenance="synthetic_demo")


def test_chronological_split_and_no_future_leakage() -> None:
    """Train timestamps strictly precede test; future mutation leaves train untouched."""
    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=180)
    out = train_time_aware_fault_classifier(
        df,
        provenance="synthetic_demo",
        is_synthetic_only=True,
        train_ratio=0.85,
        gap_minutes=5,
        random_seed=42,
    )
    assert out.train_end < out.test_start
    assert set(out.classes) == {
        "normal",
        "overheating",
        "abnormal_vibration",
        "voltage_instability",
    }

    # Mutating test-window sensor values must NOT affect fitted scaler or model
    df_mutated = df.copy()
    cutoff = out.train_end.strftime("%Y-%m-%d %H:%M:%S%z")
    future_mask = df_mutated["timestamp"] > cutoff
    df_mutated.loc[future_mask, "temperature"] = 999.0
    out_mutated = train_time_aware_fault_classifier(
        df_mutated,
        provenance="synthetic_demo",
        is_synthetic_only=True,
        split_time=out.train_end,
        gap_minutes=5,
        random_seed=42,
    )
    assert out.preprocessor.metadata() == out_mutated.preprocessor.metadata()
    np.testing.assert_allclose(
        out.model.feature_importances_,
        out_mutated.model.feature_importances_,
    )


def test_predict_with_confidence_marks_uncertain_below_threshold() -> None:
    """Threshold 0.99 forces uncertain labels when confidence is lower."""
    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=180)
    out = train_time_aware_fault_classifier(
        df,
        provenance="synthetic_demo",
        is_synthetic_only=True,
        train_ratio=0.85,
        random_seed=42,
    )
    preds = predict_with_confidence(
        out.model,
        out.preprocessor,
        out.test_df,
        confidence_threshold=0.999,
    )
    assert "uncertain" in set(preds["gated_prediction"])


def test_train_fault_classifier_from_db_persists_model_run(
    temp_db_url: str, tmp_path: Path
) -> None:
    """Service trains on seeded DB, records ModelRun, and rejects unlabelled DBs."""
    with pytest.raises(AnomalyServiceError, match="No labelled readings"):
        anomaly_service.train_fault_classifier_from_db(
            database_url=temp_db_url, models_dir=tmp_path
        )

    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    res = anomaly_service.train_fault_classifier_from_db(
        train_ratio=0.85,
        random_seed=42,
        database_url=temp_db_url,
        models_dir=tmp_path,
    )
    assert res["is_synthetic_only"] is True
    assert res["provenance"] == "synthetic_demo"
    assert Path(res["artifact_path"]).is_file()

    with get_session(database_url=temp_db_url) as session:
        run = repo.get_model_run(session, res["model_run_id"])
        assert run is not None
        assert run.model_name == "random_forest"
        assert run.random_seed == 42
        assert run.feature_schema_json is not None
        assert run.train_start is not None
        assert run.train_end is not None
