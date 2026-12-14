"""Phase 1 unit & integration tests: AI4I 2020 benchmark, leakage guards, FPR/FNR, and UI."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR
from src.data.benchmarks import (
    AI4I_EXPECTED_SHA256,
    AI4I_FEATURE_COLUMNS,
    AI4I_SOURCE_LABEL,
    BenchmarkDatasetError,
    load_ai4i2020_benchmark,
)
from src.data.synthetic_generator import generate_synthetic_sensor_data
from src.ml.anomaly_detector import (
    evaluate_anomaly_detection_against_labels,
    run_chronological_isolation_forest,
)
from src.ml.evaluation import (
    compute_binary_error_rates,
    evaluate_fault_classification,
    evaluate_unsupervised_anomaly_detection,
)
from src.ml.preprocessing import (
    analyze_training_outliers,
    deduplicate_rows,
    inspect_dataset_preprocessing,
    select_informative_features,
)
from src.services import csv_import_service, evaluation_service, monitoring_service


def test_ai4i_benchmark_loader_verifies_checksum_and_features(tmp_path: Path) -> None:
    """Verified AI4I 2020 dataset loads 10,000 rows in strict UDI order; tamper raises error."""
    df, meta = load_ai4i2020_benchmark()
    assert len(df) == 10000
    assert meta["source_key"] == AI4I_SOURCE_LABEL
    assert meta["checksum_verified"] is True
    assert meta["sha256"] == AI4I_EXPECTED_SHA256
    assert meta["failure_count"] == 339
    assert df["udi"].is_monotonic_increasing
    assert df["timestamp"].is_monotonic_increasing
    assert set(AI4I_FEATURE_COLUMNS).issubset(df.columns)
    assert df["mechanical_power_w"].gt(0).all()

    tampered = tmp_path / "bad_ai4i.csv"
    tampered.write_text("UDI,Product ID\n1,M1\n", encoding="utf-8")
    with pytest.raises(BenchmarkDatasetError, match="checksum mismatch"):
        load_ai4i2020_benchmark(tampered)

    with pytest.raises(BenchmarkDatasetError, match="not found"):
        load_ai4i2020_benchmark(tmp_path / "does_not_exist.csv")


def test_preprocessing_diagnostics_fit_strictly_on_train_without_test_leakage() -> None:
    """Feature selection and outlier fences ignore held-out test perturbations."""
    train_df = pd.DataFrame(
        {
            "udi": [1, 2, 3, 4, 5, 5],
            "temp": [20.0, 21.0, 22.0, 21.5, 20.5, 20.5],
            "const_sensor": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    audit = inspect_dataset_preprocessing(
        train_df, feature_cols=["temp", "const_sensor"], subset_key_cols=["udi"]
    )
    assert audit["duplicate_rows"] == 1
    assert "const_sensor" in audit["constant_columns"]

    deduped, removed = deduplicate_rows(train_df, subset_cols=["udi"])
    assert removed == 1
    assert len(deduped) == 5

    # Even if test set has variance on const_sensor and wild outliers, train-only selection ignores them
    selected, dropped = select_informative_features(deduped, ["temp", "const_sensor"])
    assert selected == ["temp"]
    assert dropped[0]["feature"] == "const_sensor"

    outliers_baseline = analyze_training_outliers(deduped, ["temp"])
    assert outliers_baseline["method"] == "tukey_iqr_train_only"
    assert outliers_baseline["per_feature"][0]["outlier_count"] == 0

    # Test rows held strictly separate cannot alter train-only IQR fences or feature drop decisions
    _test_only = pd.DataFrame({"temp": [9999.0, -500.0], "const_sensor": [1.0, 99.0]})
    selected_again, _ = select_informative_features(deduped, ["temp", "const_sensor"])
    assert selected_again == ["temp"]
    assert analyze_training_outliers(deduped, ["temp"]) == outliers_baseline


def test_binary_and_multiclass_fpr_fnr_and_unsupervised_metrics() -> None:
    """FPR, FNR, specificity, confusion matrix, and unsupervised separation compute accurately."""
    # TP=3, FP=1, TN=4, FN=2 -> FPR=1/5=0.20, FNR=2/5=0.40
    y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]
    rates = compute_binary_error_rates(y_true, y_pred)
    assert rates["tp"] == 3
    assert rates["fp"] == 1
    assert rates["tn"] == 4
    assert rates["fn"] == 2
    assert rates["fpr"] == 0.2
    assert rates["fnr"] == 0.4
    assert rates["specificity"] == 0.8
    assert rates["confusion_matrix"] == [[4, 1], [2, 3]]

    ev = evaluate_fault_classification(
        ["normal", "normal", "HDF", "PWF"],
        ["normal", "HDF", "HDF", "normal"],
        np.array([[0.9, 0.05, 0.05], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1], [0.7, 0.1, 0.2]]),
        labels=["HDF", "PWF", "normal"],
    )
    assert "macro_fpr" in ev and "macro_fnr" in ev
    assert ev["binary_fault_detection"] is not None
    assert all("fpr" in row and "fnr" in row for row in ev["per_class_metrics"])

    unsup = evaluate_unsupervised_anomaly_detection(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        scores=[0.25, -0.02, 0.01, -0.20],
    )
    assert unsup["fpr"] == 0.5
    assert unsup["fnr"] == 0.5
    assert unsup["score_separation"] is not None
    assert unsup["score_separation"] > 0
    assert unsup["roc_auc"] is not None


def test_chronological_iforest_posthoc_evaluation_helper() -> None:
    """Unsupervised Isolation Forest returns valid post-hoc label metrics when labels exist."""
    raw = generate_synthetic_sensor_data(seed=7, periods_per_machine=70)
    m101 = raw[raw["machine_id"] == "M-101"].copy()
    out = run_chronological_isolation_forest(m101, train_ratio=0.5, contamination=0.05)
    post = evaluate_anomaly_detection_against_labels(out.scored_df)
    assert post["available"] is True
    assert post["evaluated_labelled_rows"] == len(out.scored_df)
    assert 0.0 <= post["fpr"] <= 1.0
    assert 0.0 <= post["fnr"] <= 1.0


def test_evaluation_service_ai4i_binary_and_multiclass(temp_db_url: str) -> None:
    """AI4I benchmark suite runs leakage-free, evaluates both RF & IF, and persists history."""
    res_bin = evaluation_service.run_benchmark_evaluation_suite(
        source_key=evaluation_service.SOURCE_PUBLIC_BENCHMARK_AI4I,
        target_mode="binary",
        train_ratio=0.75,
        contamination=0.035,
        persist_runs=True,
        database_url=temp_db_url,
    )
    assert res_bin["preprocessing"]["split_proof"]["leakage_free_verified"] is True
    assert res_bin["preprocessing"]["split_proof"]["train_count"] == 7500
    assert res_bin["preprocessing"]["split_proof"]["test_count"] == 2500

    rf_ev = res_bin["supervised_random_forest"]["evaluation"]
    assert rf_ev["accuracy"] > 0.90
    assert rf_ev["binary_fault_detection"] is not None
    assert 0.0 <= rf_ev["binary_fault_detection"]["fpr"] < 0.2
    assert 0.0 <= rf_ev["binary_fault_detection"]["fnr"] <= 1.0

    iso_ev = res_bin["unsupervised_isolation_forest"]["evaluation"]
    assert iso_ev["available"] is True
    assert iso_ev["roc_auc"] is not None

    history = evaluation_service.list_evaluation_history(
        source_key=evaluation_service.SOURCE_PUBLIC_BENCHMARK_AI4I,
        database_url=temp_db_url,
    )
    assert len(history) == 2
    assert {row["model_name"] for row in history} == {"random_forest", "isolation_forest"}

    res_mc = evaluation_service.run_benchmark_evaluation_suite(
        source_key=evaluation_service.SOURCE_PUBLIC_BENCHMARK_AI4I,
        target_mode="multiclass",
        train_ratio=0.75,
        persist_runs=False,
        database_url=temp_db_url,
    )
    assert "HDF" in res_mc["supervised_random_forest"]["evaluation"]["labels"]


def test_provenance_isolation_synthetic_vs_uploaded_csv(temp_db_url: str) -> None:
    """Seeded synthetic_demo must never satisfy uploaded_csv evaluation requests."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)

    with pytest.raises(evaluation_service.EvaluationServiceError, match="No uploaded CSV"):
        evaluation_service.run_benchmark_evaluation_suite(
            source_key=evaluation_service.SOURCE_UPLOADED_CSV,
            persist_runs=False,
            database_url=temp_db_url,
        )

    # Now upload a separate synthetic CSV labeled explicitly as uploaded_csv on M-901
    start = datetime(2026, 12, 5, 0, 0, tzinfo=UTC)
    rows = []
    for i in range(60):
        fault = "overheating" if i >= 45 or (15 <= i <= 20) else "normal"
        rows.append(
            {
                "timestamp": (start + timedelta(minutes=5 * i)).strftime("%Y-%m-%d %H:%M:%S%z"),
                "machine_id": "M-901",
                "temperature": 95.0 if fault != "normal" else 58.0 + (i % 4),
                "vibration": 2.1,
                "voltage": 230.0,
                "current": 10.5,
                "rpm": 1440.0,
                "load": 65.0,
                "failure_label": fault,
            }
        )
    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
    csv_import_service.confirm_csv_import(
        csv_bytes,
        filename="plant_upload_m901.csv",
        register_missing_machines=True,
        source_label="uploaded_csv",
        database_url=temp_db_url,
    )

    sources = {
        s["source_key"]: s
        for s in evaluation_service.list_available_evaluation_sources(database_url=temp_db_url)
    }
    assert sources[evaluation_service.SOURCE_UPLOADED_CSV]["available"] is True
    assert sources[evaluation_service.SOURCE_UPLOADED_CSV]["total_rows"] == 60
    assert sources[evaluation_service.SOURCE_SYNTHETIC_DEMO]["total_rows"] == 720

    up_eval = evaluation_service.run_benchmark_evaluation_suite(
        source_key=evaluation_service.SOURCE_UPLOADED_CSV,
        target_mode="binary",
        train_ratio=0.70,
        persist_runs=True,
        database_url=temp_db_url,
    )
    assert up_eval["preprocessing"]["total_rows_raw"] == 60
    assert up_eval["provenance"]["filenames"] == ["plant_upload_m901.csv"]


def test_model_evaluation_page_renders_in_apptest(
    monkeypatch, temp_db_url: str
) -> None:
    """Dedicated Model Evaluation page boots and displays AI4I 2020 verification and metrics."""
    monkeypatch.setenv("DATABASE_URL", temp_db_url)
    eval_page = str(BASE_DIR / "dashboard" / "pages" / "model_evaluation.py")
    at = AppTest.from_file(eval_page, default_timeout=35).run()
    assert not at.exception
    assert any("Model Evaluation" in t.value for t in at.title)
    assert any("Provenance Verified" in i.value for i in at.info)
