"""Tests for Modules N & O: ReportLab PDF, CSV evidence export, and Settings."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR
from src.services import (
    anomaly_service,
    investigation_service,
    monitoring_service,
    report_service,
)


def test_pdf_and_csv_report_exports_and_persistence(
    temp_db_url: str, tmp_path: Path
) -> None:
    """Verify valid %PDF- bytes, CSV row accuracy, model provenance, and DB persistence."""
    reports_dir = tmp_path / "reports"
    models_dir = tmp_path / "models"
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    anomaly_service.detect_machine_anomalies(
        "M-101", database_url=temp_db_url, models_dir=models_dir
    )

    mon = monitoring_service.get_monitoring_payload("M-101", database_url=temp_db_url)
    start_ts = mon["readings_df"]["timestamp"].min().to_pydatetime()
    end_ts = mon["readings_df"]["timestamp"].max().to_pydatetime()

    case = investigation_service.create_case(
        machine_id="M-101",
        title="Overheating Forensic Report <Check & Review>",
        incident_start=start_ts,
        incident_end=end_ts,
        observed_symptoms="Temperature > 85 C and rising current",
        notes="Inspect cooling loop & bearings.",
        database_url=temp_db_url,
    )
    investigation_service.auto_extract_window_evidence(case["id"], database_url=temp_db_url)
    attached = investigation_service.list_case_evidence(case["id"], database_url=temp_db_url)
    assert attached

    pdf_out = report_service.export_investigation_pdf(
        case["id"], reports_dir=reports_dir, database_url=temp_db_url
    )
    assert pdf_out["pdf_bytes"].startswith(b"%PDF-")
    assert len(pdf_out["pdf_bytes"]) > 1500
    assert Path(pdf_out["file_path"]).is_file()
    assert pdf_out["model_versions"]
    assert pdf_out["data_quality"]["total_rows"] > 0
    assert pdf_out["evidence_count"] == len(attached)

    csv_out = report_service.export_evidence_csv(
        case["id"], reports_dir=reports_dir, database_url=temp_db_url
    )
    assert Path(csv_out["file_path"]).is_file()
    parsed_csv = pd.read_csv(io.BytesIO(csv_out["csv_bytes"]))
    assert len(parsed_csv) == len(attached)
    assert set(parsed_csv["evidence_id"].tolist()) == {e["id"] for e in attached}

    history = report_service.list_case_reports(case["id"], database_url=temp_db_url)
    assert len(history) == 2
    assert {h["report_type"] for h in history} == {"pdf", "csv"}


def test_reset_demo_db_and_reports_settings_pages(
    temp_db_url: str, monkeypatch
) -> None:
    """Reports and Settings pages render cleanly and demo DB reset works idempotently."""
    monkeypatch.setenv("DATABASE_URL", temp_db_url)

    # Empty state on reports & settings
    rep_empty = AppTest.from_file(
        str(BASE_DIR / "dashboard" / "pages" / "reports.py"), default_timeout=15
    ).run()
    assert not rep_empty.exception
    assert any("No investigation cases exist yet" in i.value for i in rep_empty.info)

    reset_res = monitoring_service.reset_demo_database(
        reseed=True, database_url=temp_db_url
    )
    assert reset_res["reset_completed"] is True
    assert reset_res["reseeded"] is True
    assert reset_res["machines_created"] >= 4

    set_seeded = AppTest.from_file(
        str(BASE_DIR / "dashboard" / "pages" / "settings.py"), default_timeout=15
    ).run()
    assert not set_seeded.exception
    assert any("Known Prototype Limitations" in m.value for m in set_seeded.markdown)
