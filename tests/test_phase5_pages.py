"""Phase 5 tests for Anomaly Analysis & Investigation Dashboard pages."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.pages.anomaly_analysis import (
    build_anomaly_breakdown_figures,
    compute_anomaly_kpis,
    filter_anomalies_by_severity,
    inspect_anomaly_context,
)
from dashboard.pages.investigations import (
    build_case_timeline_figure,
    build_cases_by_machine_figure,
    filter_evidence_rows,
)
from src.config import BASE_DIR
from src.services import anomaly_service, investigation_service, monitoring_service

ANOM_PATH = str(BASE_DIR / "dashboard" / "pages" / "anomaly_analysis.py")
INV_PATH = str(BASE_DIR / "dashboard" / "pages" / "investigations.py")


def test_anomaly_helpers_severity_kpis_charts_and_missing_context() -> None:
    """Pure helpers filter severities, count KPIs, build charts, and handle missing readings."""
    t0 = datetime(2026, 12, 1, 18, 0, tzinfo=UTC)
    sample_rows = [
        {
            "id": 1,
            "machine_id": "M-101",
            "timestamp": t0,
            "timestamp_str": "2026-12-01 18:00:00 UTC",
            "anomaly_score": -0.15,
            "threshold_used": 0.0,
            "severity": "high",
            "review_status": "confirmed",
            "prediction_status": "Confirmed Failure",
            "contributing_sensors": ["temperature"],
            "explanation": "High temp",
        },
        {
            "id": 2,
            "machine_id": "M-102",
            "timestamp": t0 + timedelta(minutes=10),
            "timestamp_str": "2026-12-01 18:10:00 UTC",
            "anomaly_score": -0.06,
            "threshold_used": 0.0,
            "severity": "moderate",
            "review_status": "unreviewed",
            "prediction_status": "Unreviewed Statistical Prediction",
            "contributing_sensors": ["vibration"],
            "explanation": "Moderate vib",
        },
        {
            "id": 3,
            "machine_id": "M-101",
            "timestamp": t0 + timedelta(minutes=20),
            "timestamp_str": "2026-12-01 18:20:00 UTC",
            "anomaly_score": -0.02,
            "threshold_used": 0.0,
            "severity": "low",
            "review_status": "false_positive",
            "prediction_status": "False Positive",
            "contributing_sensors": [],
            "explanation": "Mild outlier",
        },
    ]

    only_high_mod = filter_anomalies_by_severity(sample_rows, ["high", "moderate"])
    assert [r["id"] for r in only_high_mod] == [1, 2]

    kpis = compute_anomaly_kpis(sample_rows)
    assert kpis == {
        "total": 3,
        "high": 1,
        "moderate": 1,
        "low": 1,
        "unreviewed": 1,
        "confirmed": 1,
        "false_positive": 1,
    }

    assert build_anomaly_breakdown_figures([]) == {}
    figs = build_anomaly_breakdown_figures(sample_rows)
    assert {"by_machine", "by_sensor", "by_severity", "timeline"} == set(figs.keys())

    # Missing reading data never invents sensor numbers
    ctx_missing = inspect_anomaly_context(sample_rows[0], pd.DataFrame(), None)
    assert len(ctx_missing) == 6
    assert all(row["actual_value"] == "Unavailable" for row in ctx_missing)
    assert all(row["threshold_status"] == "Missing" for row in ctx_missing)


def test_anomaly_dashboard_empty_filters_review_and_model_run_history(
    monkeypatch, tmp_path: Path
) -> None:
    """Anomaly page handles empty DB, combined filters, review workflow, and ModelRuns."""
    db_url = f"sqlite:///{(tmp_path / 'p5_anom.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    # 1. Empty DB (no machines)
    at_empty = AppTest.from_file(ANOM_PATH, default_timeout=15).run()
    assert not at_empty.exception
    assert any("No machines available" in i.value for i in at_empty.info)

    # 2. Seeded DB + zero anomalies yet
    monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)
    at_no_anom = AppTest.from_file(ANOM_PATH, default_timeout=15).run()
    assert not at_no_anom.exception
    assert any("No flagged anomalies match the active filters" in i.value for i in at_no_anom.info)

    # 3. Persist IF anomalies & RF ModelRun
    models_dir = tmp_path / "models"
    anomaly_service.detect_machine_anomalies(
        "M-101", database_url=db_url, models_dir=models_dir
    )
    anomaly_service.train_fault_classifier_from_db(
        database_url=db_url, models_dir=models_dir
    )

    all_m101 = anomaly_service.list_filtered_anomalies(
        machine_id="M-101", database_url=db_url
    )
    target_anom = next(a for a in all_m101 if "temperature" in a["contributing_sensors"])
    anomaly_service.review_anomaly(
        target_anom["id"],
        review_status="confirmed",
        reviewer_notes="Verified thermal drift",
        database_url=db_url,
    )

    at = AppTest.from_file(ANOM_PATH, default_timeout=15).run()
    assert not at.exception
    md_all = "\n".join(m.value for m in at.markdown)
    assert "Latest Random Forest Run #" in md_all
    assert "Latest Isolation Forest Run #" in md_all

    # Filter to confirmed + temperature + exact severity
    at.selectbox(key="anom_filter_machine").set_value("M-101")
    at.selectbox(key="anom_filter_sensor").set_value("temperature")
    at.multiselect(key="anom_filter_status").set_value(["confirmed"])
    at.multiselect(key="anom_filter_severity").set_value([target_anom["severity"]])
    at.run()
    assert not at.exception
    assert len(at.dataframe) >= 1
    filtered_df = at.dataframe[0].value
    assert len(filtered_df) == 1
    assert filtered_df.iloc[0]["id"] == target_anom["id"]
    assert filtered_df.iloc[0]["prediction_vs_confirmed"] == "Confirmed Failure"

    # Update review status back to false_positive via UI form
    for sb in at.selectbox:
        if sb.label.startswith("Review Decision"):
            sb.set_value("false_positive")
    for btn in at.button:
        if btn.label == "Update Review Status":
            btn.click()
            break
    at.run()
    assert not at.exception
    updated = anomaly_service.list_filtered_anomalies(
        machine_id="M-101", review_status="false_positive", database_url=db_url
    )
    assert any(a["id"] == target_anom["id"] for a in updated)


def test_investigation_helpers_evidence_filter_and_timeline_figures() -> None:
    """Investigation helpers filter evidence cleanly and build machine/timeline charts."""
    ev_rows = [
        {"id": 1, "evidence_type": "anomaly", "stance": "supporting"},
        {"id": 2, "evidence_type": "threshold_breach", "stance": "contradicting"},
        {"id": 3, "evidence_type": "manual_note", "stance": "context"},
    ]
    assert [e["id"] for e in filter_evidence_rows(ev_rows, evidence_type="All", stance="All")] == [
        1,
        2,
        3,
    ]
    assert [e["id"] for e in filter_evidence_rows(ev_rows, evidence_type="anomaly")] == [1]
    assert [e["id"] for e in filter_evidence_rows(ev_rows, stance="contradicting")] == [2]

    assert build_cases_by_machine_figure([]) is None
    fig_cases = build_cases_by_machine_figure([{"machine_id": "M-101"}, {"machine_id": "M-101"}])
    assert fig_cases is not None
    assert list(fig_cases.data[0].y) == [2]

    assert build_case_timeline_figure({"events": []}, 1) is None
    fig_tl = build_case_timeline_figure(
        {
            "events": [
                {
                    "timestamp": datetime(2026, 12, 1, 14, 0, tzinfo=UTC),
                    "stage": "anomaly_flagged",
                    "title": "Temp spike",
                    "source": "ml",
                    "details": "High temp",
                }
            ]
        },
        case_id=1,
    )
    assert fig_tl is not None


def test_investigations_dashboard_search_filters_hypotheses_timeline_and_crud(
    monkeypatch, tmp_path: Path
) -> None:
    """Investigation dashboard handles empty DB, search/status/machine filters, evidence, timeline, hypotheses, & CRUD."""
    db_url = f"sqlite:///{(tmp_path / 'p5_inv.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)

    # Empty cases state
    at_empty = AppTest.from_file(INV_PATH, default_timeout=15).run()
    assert not at_empty.exception
    assert any("No investigation cases match" in i.value for i in at_empty.info)

    # Populate cases + anomalies
    anomaly_service.detect_machine_anomalies(
        "M-101", database_url=db_url, models_dir=tmp_path / "models"
    )
    mon = monitoring_service.get_monitoring_payload("M-101", database_url=db_url)
    s_ts = mon["readings_df"]["timestamp"].min().to_pydatetime()
    e_ts = mon["readings_df"]["timestamp"].max().to_pydatetime()

    c1 = investigation_service.create_case(
        machine_id="M-101",
        title="Pump Bearing Overheating Event",
        incident_start=s_ts,
        incident_end=e_ts,
        observed_symptoms="Coolant temperature climbed steeply",
        database_url=db_url,
    )
    investigation_service.create_case(
        machine_id="M-102",
        title="Motor Voltage Fluctuation",
        incident_start=s_ts,
        incident_end=e_ts,
        status="in_review",
        observed_symptoms="Phase dip noted",
        database_url=db_url,
    )
    investigation_service.auto_extract_window_evidence(c1["id"], database_url=db_url)
    investigation_service.attach_evidence(
        c1["id"],
        evidence_type="manual_note",
        stance="context",
        description="Operator log check on bearing housing",
        database_url=db_url,
    )

    at = AppTest.from_file(INV_PATH, default_timeout=15).run()
    assert not at.exception
    assert len(at.dataframe) >= 1
    assert len(at.dataframe[0].value) == 2

    # Combined keyword + machine + status filtering
    at.text_input(key="inv_search_query").set_value("bearing overheating")
    at.selectbox(key="inv_filter_machine").set_value("M-101")
    at.selectbox(key="inv_filter_status").set_value("open")
    at.run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 1
    assert at.dataframe[0].value.iloc[0]["id"] == c1["id"]

    # Evidence filter checks
    at.selectbox(key="inv_ev_type_filter").set_value("manual_note")
    at.selectbox(key="inv_ev_stance_filter").set_value("context")
    at.run()
    assert not at.exception
    assert len(at.dataframe[1].value) == 1
    assert "Operator log check" in at.dataframe[1].value.iloc[0]["description"]

    # Hypotheses, correlation warnings, & timeline markers rendered in page
    assert any(
        "cannot prove" in w.value.lower() or "correlation" in w.value.lower()
        for w in at.warning
    )
    assert any(
        "possible hypotheses" in i.value.lower() and "never prove physical root cause" in i.value.lower()
        for i in at.info
    )
    assert any("Candidate Hypothesis" in c.value for c in at.caption)
    md_text = "\n".join(m.value for m in at.markdown)
    assert "Timeline Events" in md_text

    # Existing Case Update CRUD workflow works via form
    for ti in at.text_input:
        if ti.label == "Reviewed By":
            ti.set_value("qa_engineer")
            break
    for btn in at.button:
        if btn.label == "Save Case Updates":
            btn.click()
            break
    at.run()
    assert not at.exception
    refreshed = investigation_service.get_case(c1["id"], database_url=db_url)
    assert refreshed["reviewed_by"] == "qa_engineer"

    # Clear Filters restores both cases
    at.button(key="inv_clear_filters").click().run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 2
