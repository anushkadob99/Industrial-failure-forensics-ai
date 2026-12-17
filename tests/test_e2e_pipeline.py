"""Issue #23: End-to-end integration and multi-page Streamlit regression tests."""

from __future__ import annotations

import io
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR
from src.data.synthetic_generator import generate_synthetic_sensor_data
from src.services import (
    anomaly_service,
    csv_import_service,
    investigation_service,
    monitoring_service,
    report_service,
)


def test_full_e2e_forensic_pipeline(temp_db_url: str, tmp_path: Path) -> None:
    """Exercise CSV -> validation -> SQLite -> ML -> forensics -> what-if -> PDF/CSV."""
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    # 1. Generate synthetic multi-machine CSV telemetry and preview/confirm ingestion
    raw_df = generate_synthetic_sensor_data(seed=99, periods_per_machine=90)
    csv_bytes = raw_df.to_csv(index=False).encode("utf-8")

    preview = csv_import_service.preview_csv_import(
        csv_bytes, filename="e2e_fleet.csv", database_url=temp_db_url
    )
    assert preview["validation"].is_valid_schema is True
    assert preview["accepted_rows"] == len(raw_df)
    assert preview["duplicate_rows"] == 0

    imported = csv_import_service.confirm_csv_import(
        csv_bytes,
        filename="e2e_fleet.csv",
        register_missing_machines=True,
        source_label="synthetic",
        database_url=temp_db_url,
    )
    assert imported["inserted_rows"] == len(raw_df)

    # Re-importing exact same CSV is blocked cleanly via SHA-256 checksum
    with pytest.raises(csv_import_service.CsvImportServiceError, match="Duplicate CSV"):
        csv_import_service.confirm_csv_import(
            csv_bytes,
            filename="e2e_fleet.csv",
            register_missing_machines=True,
            database_url=temp_db_url,
        )

    # 2. Fleet Overview, Monitoring, and Data Quality
    overview = monitoring_service.get_fleet_overview(database_url=temp_db_url)
    assert overview["total_machines"] == 4
    assert overview["machines_with_readings"] == 4
    assert sum(r["reading_count"] for r in overview["machine_rows"]) == len(raw_df)

    mon = monitoring_service.get_monitoring_payload("M-101", database_url=temp_db_url)
    assert not mon["readings_df"].empty
    qual = monitoring_service.get_machine_data_quality("M-101", database_url=temp_db_url)
    assert qual["total_rows"] == 90

    # 3. Isolation Forest anomaly detection + Random Forest classifier evaluation
    anom_out = anomaly_service.detect_machine_anomalies(
        "M-101", database_url=temp_db_url, models_dir=models_dir
    )
    assert anom_out["anomaly_count"] >= 1
    assert anom_out["evaluated_count"] > 0

    clf_out = anomaly_service.train_fault_classifier_from_db(
        database_url=temp_db_url, models_dir=models_dir
    )
    assert clf_out["evaluation"]["accuracy"] >= 0.0
    assert clf_out["provenance"] == "synthetic"

    # 4. Investigation case, evidence extraction, maintenance, hypotheses, & timeline
    start_ts = mon["readings_df"]["timestamp"].min().to_pydatetime()
    end_ts = mon["readings_df"]["timestamp"].max().to_pydatetime()
    case = investigation_service.create_case(
        machine_id="M-101",
        title="E2E Bearing Thermal Incident",
        incident_start=start_ts,
        incident_end=end_ts,
        observed_symptoms="Sustained high temperature and rising vibration",
        notes="E2E audit check.",
        database_url=temp_db_url,
    )
    monitoring_service.add_maintenance_event(
        machine_id="M-101",
        event_date=end_ts + timedelta(minutes=10),
        action="Coolant valve inspection",
        downtime_minutes=35.0,
        database_url=temp_db_url,
    )
    ext = investigation_service.auto_extract_window_evidence(
        case["id"], database_url=temp_db_url
    )
    assert ext["evidence_added"] >= 1

    investigation_service.add_or_update_timeline_event(
        case["id"],
        event_time=start_ts + timedelta(minutes=30),
        stage="manual_observation",
        description="Operator noticed warm pump casing.",
        edited_by="lead_engineer",
        database_url=temp_db_url,
    )

    hyp = investigation_service.generate_case_hypotheses(
        case["id"], database_url=temp_db_url
    )
    assert hyp["hypotheses"][0]["hypothesis_id"] == "H1_OVERHEATING"

    timeline = investigation_service.get_case_timeline(
        case["id"], database_url=temp_db_url
    )
    assert any(e["stage"] == "baseline" for e in timeline["events"])
    assert any(e["stage"] == "recovery_maintenance" for e in timeline["events"])

    # 5. Sensor relationships, non-destructive What-If, and Explainability
    rel = investigation_service.analyze_case_relationships(
        case["id"], database_url=temp_db_url
    )
    assert rel["sufficient_data"] is True
    assert not rel["matrix"].empty

    what_if = investigation_service.simulate_what_if_scenario(
        "M-101",
        investigation_id=case["id"],
        adjustments={"temperature": {"delta": -20.0}},
        include_models=True,
        database_url=temp_db_url,
    )
    assert "Hypothetical scenario" in what_if["hypothetical_label"]
    assert what_if["baseline"]["ml_anomaly"] is not None

    explain = investigation_service.get_explainability_report(
        investigation_id=case["id"], database_url=temp_db_url
    )
    assert explain["classifier_explainability"]["available"] is True
    assert explain["baseline_deltas"]
    assert explain["rule_traceability"]

    # 6. ReportLab PDF and CSV evidence export
    pdf_res = report_service.export_investigation_pdf(
        case["id"], reports_dir=reports_dir, database_url=temp_db_url
    )
    assert pdf_res["pdf_bytes"].startswith(b"%PDF-")
    assert Path(pdf_res["file_path"]).is_file()

    csv_res = report_service.export_evidence_csv(
        case["id"], reports_dir=reports_dir, database_url=temp_db_url
    )
    parsed = pd.read_csv(io.BytesIO(csv_res["csv_bytes"]))
    assert len(parsed) == pdf_res["evidence_count"]
    assert len(report_service.list_case_reports(case["id"], database_url=temp_db_url)) == 2


def test_all_streamlit_pages_e2e_regression_sweep(
    temp_db_url: str, tmp_path: Path, monkeypatch
) -> None:
    """Every Streamlit page renders without uncaught exceptions on a realistic seeded DB."""
    models_dir = tmp_path / "models"
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    anomaly_service.detect_machine_anomalies(
        "M-101", database_url=temp_db_url, models_dir=models_dir
    )
    mon = monitoring_service.get_monitoring_payload("M-101", database_url=temp_db_url)
    case = investigation_service.create_case(
        machine_id="M-101",
        title="UI Sweep Case",
        incident_start=mon["readings_df"]["timestamp"].min().to_pydatetime(),
        incident_end=mon["readings_df"]["timestamp"].max().to_pydatetime(),
        database_url=temp_db_url,
    )
    investigation_service.auto_extract_window_evidence(case["id"], database_url=temp_db_url)

    monkeypatch.setenv("DATABASE_URL", temp_db_url)
    page_paths = [
        BASE_DIR / "dashboard" / "app.py",
        BASE_DIR / "dashboard" / "pages" / "overview.py",
        BASE_DIR / "dashboard" / "pages" / "machines.py",
        BASE_DIR / "dashboard" / "pages" / "data_upload.py",
        BASE_DIR / "dashboard" / "pages" / "monitoring.py",
        BASE_DIR / "dashboard" / "pages" / "live_monitoring.py",
        BASE_DIR / "dashboard" / "pages" / "anomaly_analysis.py",
        BASE_DIR / "dashboard" / "pages" / "investigations.py",
        BASE_DIR / "dashboard" / "pages" / "event_timeline.py",
        BASE_DIR / "dashboard" / "pages" / "what_if.py",
        BASE_DIR / "dashboard" / "pages" / "explainability.py",
        BASE_DIR / "dashboard" / "pages" / "recommendations.py",
        BASE_DIR / "dashboard" / "pages" / "rul_prediction.py",
        BASE_DIR / "dashboard" / "pages" / "model_evaluation.py",
        BASE_DIR / "dashboard" / "pages" / "work_orders.py",
        BASE_DIR / "dashboard" / "pages" / "maintenance_history.py",
        BASE_DIR / "dashboard" / "pages" / "reports.py",
        BASE_DIR / "dashboard" / "pages" / "settings.py",
    ]
    for page_path in page_paths:
        at = AppTest.from_file(str(page_path), default_timeout=45).run()
        assert not at.exception, f"Page {page_path.name} raised: {at.exception}"
