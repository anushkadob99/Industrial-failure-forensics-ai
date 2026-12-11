"""Tests for fault classification metrics, confusion matrix, and uncertain gating (Issue #14)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.database import repository as repo
from src.database.connection import get_session
from src.ml.evaluation import apply_uncertainty_gate, evaluate_fault_classification
from src.services import anomaly_service, monitoring_service


def test_apply_uncertainty_gate_boundary() -> None:
    """Predictions strictly below 0.60 return 'uncertain'; >= 0.60 pass through."""
    preds = ["overheating", "abnormal_vibration", "normal"]
    confs = [0.599, 0.60, 0.85]
    gated = apply_uncertainty_gate(preds, confs, threshold=0.60)
    assert gated == ["uncertain", "abnormal_vibration", "normal"]


def test_evaluate_fault_classification_metrics_matrix_and_baseline() -> None:
    """Metrics, confusion matrix shape, always-normal baseline, and uncertain count match."""
    y_true = ["normal", "normal", "overheating", "abnormal_vibration"]
    y_pred = ["normal", "overheating", "overheating", "abnormal_vibration"]
    y_proba = np.array(
        [
            [0.90, 0.05, 0.05],
            [0.45, 0.50, 0.05],  # < 0.60 -> uncertain
            [0.10, 0.80, 0.10],
            [0.05, 0.10, 0.85],
        ]
    )
    labels = ["abnormal_vibration", "normal", "overheating"]

    ev = evaluate_fault_classification(
        y_true, y_pred, y_proba, labels=labels, confidence_threshold=0.60
    )
    assert ev["accuracy"] == 0.75
    assert 0.0 <= ev["macro_precision"] <= 1.0
    assert 0.0 <= ev["macro_recall"] <= 1.0
    assert 0.0 <= ev["macro_f1"] <= 1.0
    assert len(ev["per_class_metrics"]) == 3
    assert len(ev["confusion_matrix"]) == 3
    assert len(ev["confusion_matrix"][0]) == 3
    assert ev["always_normal_baseline"]["accuracy"] == 0.5
    assert ev["uncertain_count"] == 1
    assert ev["gated_predictions"][1] == "uncertain"


def test_service_persists_full_evaluation_metrics(
    temp_db_url: str, tmp_path: Path
) -> None:
    """Service evaluates RF classifier and stores metrics + confusion matrix in DB."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    res = anomaly_service.train_fault_classifier_from_db(
        train_ratio=0.85,
        random_seed=42,
        database_url=temp_db_url,
        models_dir=tmp_path,
    )
    ev = res["evaluation"]
    assert ev["accuracy"] > ev["always_normal_baseline"]["accuracy"]
    assert len(ev["confusion_matrix"]) == 4

    with get_session(database_url=temp_db_url) as session:
        run = repo.get_model_run(session, res["model_run_id"])
        assert run is not None
        assert "macro_f1" in run.metrics_json
        assert "confusion_matrix" in run.metrics_json
        assert "always_normal_baseline" in run.metrics_json
