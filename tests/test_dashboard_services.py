"""Service-layer tests for interactive dashboard Phase 1 & Phase 2 helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.services import anomaly_service, investigation_service, monitoring_service
from src.services.anomaly_service import (
    AnomalyServiceError,
    classify_anomaly_severity,
    explain_flagged_anomaly,
    get_latest_model_run,
    list_filtered_anomalies,
)
from src.services.monitoring_service import (
    MonitoringServiceError,
    classify_machine_health,
    evaluate_reading_thresholds,
    get_machine_health_detail,
    get_recent_fleet_events,
)


def test_evaluate_reading_thresholds_bounds_and_missing() -> None:
    """Threshold evaluator separates normal, warning high/low, and missing channels."""
    statuses, exceeded = evaluate_reading_thresholds(
        {
            "temperature": 62.5,
            "vibration": 6.2,
            "voltage": 198.0,
            "current": None,
            "rpm": 1450.0,
            "load": float("nan"),
        }
    )
    by_sensor = {row["sensor"]: row for row in statuses}
    assert by_sensor["temperature"]["status"] == "normal"
    assert by_sensor["vibration"]["status"] == "warning"
    assert by_sensor["vibration"]["breach_bound"] == "warn_high"
    assert by_sensor["voltage"]["status"] == "warning"
    assert by_sensor["voltage"]["breach_bound"] == "warn_low"
    assert by_sensor["current"]["status"] == "missing"
    assert by_sensor["load"]["status"] == "missing"
    assert {e["sensor"] for e in exceeded} == {"vibration", "voltage"}


def test_classify_machine_health_states() -> None:
    """Machine health classifier cleanly separates No Data, Healthy, Warning, Critical."""
    no_data = classify_machine_health(latest_reading=None, reading_count=0)
    assert no_data["health_status"] == "No Data"

    healthy = classify_machine_health(
        latest_reading={
            "temperature": 60.0,
            "vibration": 1.8,
            "voltage": 230.0,
            "current": 10.0,
            "rpm": 1450.0,
            "load": 65.0,
        },
        reading_count=20,
    )
    assert healthy["health_status"] == "Healthy"
    assert healthy["exceeded_sensors"] == []

    warn_single = classify_machine_health(
        latest_reading={"temperature": 91.0, "vibration": 2.0},
        reading_count=10,
    )
    assert warn_single["health_status"] == "Warning"

    crit_multi_breach = classify_machine_health(
        latest_reading={"temperature": 91.0, "vibration": 6.0},
        reading_count=10,
    )
    assert crit_multi_breach["health_status"] == "Critical"

    crit_confirmed_anom = classify_machine_health(
        latest_reading={"temperature": 62.0},
        reading_count=10,
        confirmed_anomaly_count=1,
    )
    assert crit_confirmed_anom["health_status"] == "Critical"


def test_fleet_overview_health_distribution_and_events(temp_db_url: str) -> None:
    """Fleet overview computes honest health counts and aggregates sorted recent events."""
    empty = monitoring_service.get_fleet_overview(database_url=temp_db_url)
    assert empty["healthy_machines"] == 0
    assert empty["warning_machines"] == 0
    assert empty["critical_machines"] == 0
    assert empty["no_data_machines"] == 0
    assert get_recent_fleet_events(database_url=temp_db_url) == []

    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    monitoring_service.register_machine(
        machine_id="M-EMPTY",
        name="Idle Standby Pump",
        machine_type="Standby",
        database_url=temp_db_url,
    )

    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    investigation_service.create_case(
        machine_id="M-101",
        title="Thermal excursion check",
        incident_start=t0,
        incident_end=t0 + timedelta(hours=2),
        database_url=temp_db_url,
    )
    monitoring_service.add_maintenance_event(
        machine_id="M-101",
        event_date=t0 + timedelta(hours=3),
        action="Cleaned cooler fins",
        downtime_minutes=15.0,
        database_url=temp_db_url,
    )

    overview = monitoring_service.get_fleet_overview(database_url=temp_db_url)
    assert overview["total_machines"] == 5
    assert overview["no_data_machines"] == 1
    assert (
        overview["healthy_machines"]
        + overview["warning_machines"]
        + overview["critical_machines"]
        + overview["no_data_machines"]
        == overview["total_machines"]
    )
    row_map = {r["machine_id"]: r for r in overview["machine_rows"]}
    assert row_map["M-EMPTY"]["health_status"] == "No Data"
    assert row_map["M-101"]["health_status"] in {"Warning", "Critical"}
    assert row_map["M-101"]["open_investigations"] == 1

    events = get_recent_fleet_events(machine_id="M-101", limit=10, database_url=temp_db_url)
    assert len(events) == 2
    assert events[0]["event_type"] == "Maintenance"
    assert events[1]["event_type"] == "Investigation"


def test_get_machine_health_detail_handles_missing_and_populated(temp_db_url: str) -> None:
    """Machine health detail raises on unknown machine and summarizes populated state."""
    with pytest.raises(MonitoringServiceError, match="not found"):
        get_machine_health_detail("UNKNOWN-999", database_url=temp_db_url)

    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    detail = get_machine_health_detail("M-101", database_url=temp_db_url)
    assert detail["machine"]["machine_id"] == "M-101"
    assert detail["reading_count"] > 0
    assert detail["contains_synthetic_data"] is True
    assert len(detail["channel_statuses"]) == 6
    assert detail["health"]["health_status"] in {"Healthy", "Warning", "Critical"}


def test_classify_anomaly_severity_boundaries_and_missing() -> None:
    """Severity classification handles missing scores, threshold counts, and score bands."""
    assert classify_anomaly_severity(None) == "low"
    assert classify_anomaly_severity(float("nan")) == "low"
    assert classify_anomaly_severity(-0.02, threshold_used=0.0, exceedance_count=0) == "low"
    assert classify_anomaly_severity(-0.05, threshold_used=0.0, exceedance_count=0) == "moderate"
    assert classify_anomaly_severity(-0.01, threshold_used=0.0, exceedance_count=1) == "moderate"
    assert classify_anomaly_severity(-0.06, threshold_used=0.0, exceedance_count=2) == "high"
    assert classify_anomaly_severity(-0.15, threshold_used=0.0, exceedance_count=0) == "high"
    assert classify_anomaly_severity(-0.01, threshold_used=0.0, exceedance_count=3) == "high"


def test_explain_flagged_anomaly_missing_and_deviations() -> None:
    """Explanation helper gracefully handles missing readings and cites baseline deltas."""
    missing_exp = explain_flagged_anomaly(
        anomaly_score=-0.04,
        threshold_used=0.0,
        reading_values=None,
    )
    assert missing_exp["severity"] == "low"
    assert "unavailable" in missing_exp["explanation"]

    rich_exp = explain_flagged_anomaly(
        anomaly_score=-0.08,
        threshold_used=0.0,
        reading_values={"temperature": 96.0, "vibration": 2.0},
        baseline_stats={"temperature": {"mean": 65.0, "std": 5.0}},
        reviewer_notes="Bearing housing felt warm",
    )
    assert rich_exp["severity"] == "moderate"
    assert "temperature" in rich_exp["contributing_sensors"]
    assert "Threshold exceedance" in rich_exp["explanation"]
    assert "Baseline shift" in rich_exp["explanation"]
    assert "Bearing housing felt warm" in rich_exp["explanation"]


def test_list_filtered_anomalies_and_latest_model_run(
    temp_db_url: str, tmp_path: Path
) -> None:
    """Filtered anomaly queries and ModelRun lookups validate inputs and combine filters."""
    assert list_filtered_anomalies(database_url=temp_db_url) == []
    assert get_latest_model_run(database_url=temp_db_url) is None

    with pytest.raises(AnomalyServiceError, match="Invalid sensor"):
        list_filtered_anomalies(sensor="pressure", database_url=temp_db_url)
    with pytest.raises(AnomalyServiceError, match="Invalid review_status"):
        list_filtered_anomalies(review_status="ignored", database_url=temp_db_url)
    t_start = datetime(2026, 12, 2, 0, 0, tzinfo=UTC)
    with pytest.raises(AnomalyServiceError, match="end_ts must be on or after start_ts"):
        list_filtered_anomalies(
            start_ts=t_start,
            end_ts=t_start - timedelta(hours=1),
            database_url=temp_db_url,
        )

    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    models_dir = tmp_path / "models"
    detect_res = anomaly_service.detect_machine_anomalies(
        "M-101", database_url=temp_db_url, models_dir=models_dir
    )
    assert detect_res["anomaly_count"] >= 1

    latest_if = get_latest_model_run(
        model_name="isolation_forest", machine_id="M-101", database_url=temp_db_url
    )
    assert latest_if is not None
    assert latest_if["model_name"] == "isolation_forest"
    assert latest_if["machine_id"] == "M-101"

    all_anoms = list_filtered_anomalies(machine_id="M-101", database_url=temp_db_url)
    assert all_anoms
    assert all(a["prediction_status"] == "Unreviewed Statistical Prediction" for a in all_anoms)
    assert all(a["is_confirmed_failure"] is False for a in all_anoms)
    assert all(a["severity"] in {"low", "moderate", "high"} for a in all_anoms)

    first_id = all_anoms[0]["id"]
    first_ts = all_anoms[0]["timestamp"]
    first_sensors = all_anoms[0]["contributing_sensors"]
    assert first_sensors

    temp_anom = next(a for a in all_anoms if "temperature" in a["contributing_sensors"])
    anomaly_service.review_anomaly(
        temp_anom["id"],
        review_status="confirmed",
        reviewer_notes="Confirmed overheating ramp",
        database_url=temp_db_url,
    )

    confirmed = list_filtered_anomalies(
        machine_id="M-101",
        sensor="temperature",
        start_ts=temp_anom["timestamp"],
        end_ts=temp_anom["timestamp"],
        review_status="confirmed",
        database_url=temp_db_url,
    )
    assert len(confirmed) == 1
    assert confirmed[0]["id"] == temp_anom["id"]
    assert confirmed[0]["is_confirmed_failure"] is True
    assert confirmed[0]["prediction_status"] == "Confirmed Failure"

    # Sensor filter correctly isolates contributing sensor matches
    matched_first = list_filtered_anomalies(
        machine_id="M-101",
        sensor=first_sensors[0],
        start_ts=first_ts,
        end_ts=first_ts,
        database_url=temp_db_url,
    )
    assert [a["id"] for a in matched_first] == [first_id]

    assert (
        list_filtered_anomalies(
            machine_id="M-101", review_status="false_positive", database_url=temp_db_url
        )
        == []
    )


def test_list_cases_keyword_search_and_filters(temp_db_url: str) -> None:
    """Investigation case search combines cleanly with machine and status filters."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)

    c1 = investigation_service.create_case(
        machine_id="M-101",
        title="Bearing Overheating Spike",
        incident_start=t0,
        incident_end=t0 + timedelta(hours=2),
        observed_symptoms="Coolant temperature climbed above 90 C",
        notes="Inspect heat exchanger",
        database_url=temp_db_url,
    )
    investigation_service.create_case(
        machine_id="M-102",
        title="Supply Voltage Sag",
        incident_start=t0,
        incident_end=t0 + timedelta(hours=1),
        status="in_review",
        observed_symptoms="Transient dip on phase B",
        database_url=temp_db_url,
    )

    # Backward-compatible default listing
    assert len(investigation_service.list_cases(database_url=temp_db_url)) == 2
    assert len(investigation_service.list_cases(search_query="   ", database_url=temp_db_url)) == 2

    by_symptom = investigation_service.list_cases(
        search_query="heat exchanger", database_url=temp_db_url
    )
    assert [c["id"] for c in by_symptom] == [c1["id"]]

    by_combo = investigation_service.list_cases(
        machine_id="M-102",
        status="in_review",
        search_query="phase b",
        database_url=temp_db_url,
    )
    assert len(by_combo) == 1
    assert by_combo[0]["machine_id"] == "M-102"

    assert (
        investigation_service.list_cases(
            machine_id="M-101",
            status="closed",
            search_query="Bearing",
            database_url=temp_db_url,
        )
        == []
    )
