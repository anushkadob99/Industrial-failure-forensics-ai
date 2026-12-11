"""Tests for Module M explainability, baseline deltas, and rule-evidence traceability."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR
from src.data.synthetic_generator import generate_synthetic_sensor_data
from src.forensics.explainability import (
    MODEL_LIMITATIONS_NOTE,
    compute_case_baseline_deltas,
    compute_classifier_explainability,
    flatten_rule_evidence_traceability,
)
from src.forensics.root_cause import score_root_cause_hypotheses
from src.ml.fault_classifier import train_time_aware_fault_classifier
from src.services import anomaly_service, investigation_service, monitoring_service


def test_classifier_explainability_mdi_permutation_and_empty_fallback() -> None:
    """Importance breakdown includes MDI, permutation scores, and empty fallback."""
    empty_res = compute_classifier_explainability(None)
    assert empty_res["available"] is False
    assert empty_res["limitations_note"] == MODEL_LIMITATIONS_NOTE

    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=90)
    clf_out = train_time_aware_fault_classifier(
        df, provenance="synthetic", is_synthetic_only=True
    )
    bundle = {
        "model": clf_out.model,
        "preprocessor": clf_out.preprocessor,
        "feature_names": clf_out.feature_names,
    }
    exp = compute_classifier_explainability(bundle, clf_out.test_df, top_n=10)
    assert exp["available"] is True
    assert exp["permutation_evaluated"] is True
    assert len(exp["feature_importances"]) == 10
    first = exp["feature_importances"][0]
    assert first["permutation_importance"] is not None
    assert first["base_sensor"] != ""
    assert any(s["sensor"] in {"temperature", "vibration", "voltage"} for s in exp["sensor_summary"])


def test_baseline_deltas_and_rule_evidence_traceability() -> None:
    """Case deltas identify shifted channels and rule table exposes thresholds & evidence IDs."""
    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=90)
    heat = df[df["machine_id"] == "M-101"].copy().reset_index(drop=True)
    baseline = heat.iloc[:25].copy()
    incident = heat.iloc[45:].copy()

    deltas = compute_case_baseline_deltas(incident, baseline_df=baseline)
    temp_row = next(d for d in deltas if d["sensor"] == "temperature")
    assert temp_row["delta_mean"] > 5.0
    assert temp_row["z_score_vs_baseline"] > 2.0

    scored = score_root_cause_hypotheses(
        incident,
        anomalies=[{"id": 77, "review_status": "confirmed"}],
    )
    rules = flatten_rule_evidence_traceability(scored)
    assert rules
    assert any(r["rule_id"] == "H1_OVERHEATING_THRESHOLD" for r in rules)
    assert any("#77" in r["evidence_ids"] for r in rules)
    assert all("threshold" in r and "observed_value" in r for r in rules)


def test_explainability_service_and_ui(
    temp_db_url: str, tmp_path, monkeypatch
) -> None:
    """Service builds full explainability report and UI renders without errors."""
    models_dir = tmp_path / "models"
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    anomaly_service.detect_machine_anomalies(
        "M-101", database_url=temp_db_url, models_dir=models_dir
    )
    anomaly_service.train_fault_classifier_from_db(
        database_url=temp_db_url, models_dir=models_dir
    )

    mon = monitoring_service.get_monitoring_payload("M-101", database_url=temp_db_url)
    start_ts = mon["readings_df"]["timestamp"].min().to_pydatetime()
    end_ts = mon["readings_df"]["timestamp"].max().to_pydatetime()
    case = investigation_service.create_case(
        machine_id="M-101",
        title="Explainability Trace Case",
        incident_start=start_ts,
        incident_end=end_ts,
        database_url=temp_db_url,
    )
    investigation_service.auto_extract_window_evidence(case["id"], database_url=temp_db_url)

    rep = investigation_service.get_explainability_report(
        investigation_id=case["id"], database_url=temp_db_url
    )
    assert rep["limitations_note"] == MODEL_LIMITATIONS_NOTE
    assert rep["classifier_explainability"]["available"] is True
    assert rep["baseline_deltas"]
    assert rep["rule_traceability"]
    assert rep["attached_evidence"]

    monkeypatch.setenv("DATABASE_URL", temp_db_url)
    at = AppTest.from_file(
        str(BASE_DIR / "dashboard" / "pages" / "explainability.py"),
        default_timeout=15,
    ).run()
    assert not at.exception
    assert any(MODEL_LIMITATIONS_NOTE in i.value for i in at.info)
