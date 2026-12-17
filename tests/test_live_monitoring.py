"""Phase 3 tests: Simulated live telemetry, optional MQTT bridge, alert deduplication, and UI."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR
from src.data.live_simulator import (
    SIMULATED_LIVE_SOURCE_LABEL,
    LiveTelemetrySimulator,
)
from src.data.mqtt_client import (
    MqttPayloadError,
    MqttTelemetryBridge,
    load_mqtt_config,
    parse_and_validate_mqtt_payload,
)
from src.services import (
    live_monitoring_service,
    monitoring_service,
    recommendation_service,
)


def test_live_simulator_normal_vs_fault_profiles() -> None:
    """Simulator tags simulated_live provenance and reflects configured fault modes."""
    sim = LiveTelemetrySimulator(seed=7)
    normal_batch = sim.generate_batch(
        "M-101", count=5, machine_type="Centrifugal Pump", operating_mode="normal"
    )
    assert len(normal_batch) == 5
    assert all(r["source_label"] == SIMULATED_LIVE_SOURCE_LABEL for r in normal_batch)
    assert all(r["is_simulated"] is True for r in normal_batch)

    fault_batch = sim.generate_batch(
        "M-101",
        count=8,
        machine_type="Centrifugal Pump",
        operating_mode="abnormal",
        fault_profile="overheating",
        fault_severity=1.5,
    )
    assert fault_batch[-1]["temperature"] > normal_batch[-1]["temperature"] + 15.0
    assert fault_batch[-1]["breach_count"] >= 1


def test_mqtt_config_offline_fallback_and_payload_validation(monkeypatch) -> None:
    """MQTT gracefully falls back when unconfigured and strictly validates JSON payloads."""
    monkeypatch.delenv("MQTT_BROKER_HOST", raising=False)
    monkeypatch.delenv("MQTT_PASSWORD", raising=False)
    cfg = load_mqtt_config(secrets={})
    assert cfg.is_configured is False

    bridge = MqttTelemetryBridge(cfg)
    assert bridge.connect() is False
    snap = bridge.snapshot_status()
    assert snap["status"] == "unconfigured"
    assert snap["password_set"] is False

    monkeypatch.setenv("MQTT_PASSWORD", "super_secret_pw")
    cfg_pw = load_mqtt_config(secrets={"mqtt": {"broker_host": "broker.example.local"}})
    assert "super_secret_pw" not in str(cfg_pw.safe_summary())

    valid_json = '{"machine_id":"M-101","temperature":64.2,"vibration":2.1}'
    parsed = parse_and_validate_mqtt_payload(valid_json)
    assert parsed["machine_id"] == "M-101"
    assert parsed["source_label"] == "mqtt_hardware"
    assert parsed["is_simulated"] is False

    with pytest.raises(MqttPayloadError, match="Malformed"):
        parse_and_validate_mqtt_payload("{not-json")
    with pytest.raises(MqttPayloadError, match="outside plausible bounds"):
        parse_and_validate_mqtt_payload('{"machine_id":"M-101","temperature":999.0}')


def test_live_ingestion_deduplicates_alerts_and_links_recommendations_and_case(
    temp_db_url: str,
) -> None:
    """Continuing abnormal live ticks deduplicate anomalies, create recs, and escalate cleanly."""
    monitoring_service.register_machine(
        machine_id="M-LIVE-1",
        name="Live Test Pump",
        machine_type="Centrifugal Pump",
        database_url=temp_db_url,
    )

    # Custom tight threshold so first fault tick immediately breaches
    live_monitoring_service.update_machine_thresholds(
        "M-LIVE-1",
        {"temperature": {"warn_low": None, "warn_high": 75.0}},
        database_url=temp_db_url,
    )
    with pytest.raises(live_monitoring_service.LiveMonitoringServiceError, match="strictly less"):
        live_monitoring_service.update_machine_thresholds(
            "M-LIVE-1",
            {"voltage": {"warn_low": 250.0, "warn_high": 220.0}},
            database_url=temp_db_url,
        )

    sim = LiveTelemetrySimulator(seed=11)
    base_ts = datetime(2026, 12, 12, 10, 0, tzinfo=UTC)

    tick1 = sim.next_reading(
        "M-LIVE-1",
        operating_mode="abnormal",
        fault_profile="overheating",
        fault_severity=1.8,
        timestamp=base_ts,
    )
    tick1["temperature"] = 95.0
    res1 = live_monitoring_service.ingest_live_reading(tick1, database_url=temp_db_url)
    assert res1["alert_created"] is True
    assert res1["alert_deduplicated"] is False
    assert res1["health_status"] == "Critical"

    # Second abnormal tick 1 minute later inside cooldown should NOT spam a duplicate Anomaly row
    tick2 = sim.next_reading(
        "M-LIVE-1",
        operating_mode="abnormal",
        fault_profile="overheating",
        fault_severity=1.8,
        timestamp=base_ts + timedelta(minutes=1),
    )
    tick2["temperature"] = 97.5
    res2 = live_monitoring_service.ingest_live_reading(tick2, database_url=temp_db_url)
    assert res2["alert_created"] is False
    assert res2["alert_deduplicated"] is True

    # Phase 2 recommendations were generated automatically
    recs = recommendation_service.list_recommendations(
        machine_id="M-LIVE-1", database_url=temp_db_url
    )
    assert any(r["rule_code"] == "REC_HIGH_TEMPERATURE" for r in recs)

    # Escalating live alert opens Investigation case cleanly
    esc = live_monitoring_service.open_investigation_from_live_alert(
        "M-LIVE-1",
        alert_summary="Sustained temperature >= 95 C on live stream",
        database_url=temp_db_url,
    )
    assert esc["case"]["machine_id"] == "M-LIVE-1"
    assert esc["evidence_extracted"] >= 1


def test_live_monitoring_page_renders_and_steps_in_apptest(
    monkeypatch, temp_db_url: str
) -> None:
    """Live Monitoring page handles empty DB, seeded state, and manual tick stepping."""
    monkeypatch.setenv("DATABASE_URL", temp_db_url)
    page_path = str(BASE_DIR / "dashboard" / "pages" / "live_monitoring.py")

    at_empty = AppTest.from_file(page_path, default_timeout=15).run()
    assert not at_empty.exception
    assert any("Live Monitoring" in t.value for t in at_empty.title)

    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    at = AppTest.from_file(page_path, default_timeout=20).run()
    assert not at.exception
    assert any("SIMULATED TELEMETRY MODE" in w.value for w in at.warning)

    step_btn = next(b for b in at.button if "Step +1 Reading" in b.label)
    at = step_btn.click().run()
    assert not at.exception
