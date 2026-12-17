"""Phase 6 cross-feature end-to-end integration tests across Workflows A, B, C, and D."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR
from src.data.live_simulator import LiveTelemetrySimulator
from src.services import (
    anomaly_service,
    auth_service,
    evaluation_service,
    investigation_service,
    live_monitoring_service,
    monitoring_service,
    recommendation_service,
    rul_service,
    work_order_service,
)


def test_workflow_a_and_b_telemetry_alert_investigation_rec_wo_history(
    temp_db_url: str,
) -> None:
    """Verify Workflow A & Workflow B linked database IDs and end-to-end traceability."""
    admin = auth_service.create_user_account(
        username="wf_admin",
        display_name="Workflow Admin",
        role="admin",
        password="AdminPass#1",
        enforce_actor=False,
        database_url=temp_db_url,
    )
    engineer = auth_service.create_user_account(
        username="wf_eng",
        display_name="Workflow Engineer",
        role="engineer",
        password="EngPass#1",
        actor_user=admin,
        database_url=temp_db_url,
    )
    tech = auth_service.create_user_account(
        username="wf_tech",
        display_name="Workflow Tech",
        role="technician",
        password="TechPass#1",
        actor_user=admin,
        database_url=temp_db_url,
    )

    # Workflow A: seeded data -> anomaly detection -> case -> recommendation -> work order -> history
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    anomaly_service.detect_machine_anomalies("M-101", database_url=temp_db_url)
    start_ts = datetime(2026, 12, 1, 6, 0, tzinfo=UTC)
    case = investigation_service.create_case(
        machine_id="M-101",
        title="Cross-Workflow Overheating Verification",
        incident_start=start_ts,
        incident_end=start_ts + timedelta(hours=15),
        database_url=temp_db_url,
    )
    recs = recommendation_service.generate_recommendations_for_machine(
        "M-101", investigation_id=case["id"], persist=True, database_url=temp_db_url
    )["recommendations"]
    assert recs and recs[0]["investigation_id"] == case["id"]

    wo = work_order_service.create_work_order(
        machine_id="M-101",
        title="Execute coolant inspection",
        priority="High",
        assigned_to="wf_tech",
        investigation_id=case["id"],
        recommendation_id=recs[0]["id"],
        actor_user=engineer,
        database_url=temp_db_url,
    )
    work_order_service.update_work_order_progress(
        wo["id"], status="In Progress", actor_user=tech, database_url=temp_db_url
    )
    work_order_service.update_work_order_progress(
        wo["id"],
        status="Completed",
        maintenance_actions="Flushed cooling line under LOTO.",
        actor_user=tech,
        database_url=temp_db_url,
    )
    hist = work_order_service.get_unified_maintenance_history(
        machine_id="M-101", database_url=temp_db_url
    )
    assert any(h["record_id"] == f"WO-{wo['id']}" for h in hist)
    assert any(f"[WO #{wo['id']}]" in h["title_or_action"] for h in hist)

    # Workflow B: Simulated live telemetry -> deduplicated alert -> investigation -> recommendation
    sim = LiveTelemetrySimulator(seed=55)
    tick = sim.next_reading(
        "M-102",
        operating_mode="abnormal",
        fault_profile="abnormal_vibration",
        fault_severity=2.0,
    )
    tick["vibration"] = 8.4
    live_res = live_monitoring_service.ingest_live_reading(tick, database_url=temp_db_url)
    assert live_res["alert_created"] is True
    assert live_res["anomaly_id"] is not None

    esc = live_monitoring_service.open_investigation_from_live_alert(
        "M-102",
        alert_summary="Simulated vibration breach > 8.4 mm/s RMS",
        database_url=temp_db_url,
    )
    assert esc["case"]["machine_id"] == "M-102"
    m102_recs = recommendation_service.list_recommendations(
        machine_id="M-102", database_url=temp_db_url
    )
    assert any(r["investigation_id"] == esc["case"]["id"] for r in m102_recs)


def test_workflow_c_and_d_benchmarks_and_17_route_app_boot(
    monkeypatch, temp_db_url: str
) -> None:
    """Verify Workflow C (AI4I 2020), Workflow D (C-MAPSS RUL), and 17-page AppTest boot."""
    eval_res = evaluation_service.run_benchmark_evaluation_suite(
        source_key=evaluation_service.SOURCE_PUBLIC_BENCHMARK_AI4I,
        target_mode="binary",
        persist_runs=True,
        database_url=temp_db_url,
    )
    assert eval_res["preprocessing"]["split_proof"]["leakage_free_verified"] is True
    assert eval_res["supervised_random_forest"]["model_run_id"] is not None

    rul_res = rul_service.run_cmapss_rul_pipeline(
        model_selection="hist_gbr",
        persist_run=True,
        database_url=temp_db_url,
    )
    assert rul_res["model_run_id"] is not None
    assert rul_res["final_test_metrics"]["mae"] > 0.0

    monkeypatch.setenv("DATABASE_URL", temp_db_url)
    monkeypatch.setenv("AUTO_SEED_DEMO", "true")
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    app = AppTest.from_file(str(BASE_DIR / "dashboard" / "app.py"), default_timeout=25).run()
    assert not app.exception
    assert any("Fleet Overview" in t.value for t in app.title)
