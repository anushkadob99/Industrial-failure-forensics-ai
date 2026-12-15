"""Phase 2 tests: Corrective Action Recommendation Engine, safety notices, persistence, and UI."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR
from src.data.synthetic_generator import default_sensor_config
from src.forensics.recommendations import (
    ELECTRICAL_SAFETY_NOTICE,
    LOTO_SAFETY_NOTICE,
    generate_recommendations_from_telemetry,
)
from src.services import anomaly_service, monitoring_service, recommendation_service


def _sample_window(*, count: int = 12, **overrides: float) -> pd.DataFrame:
    start = datetime(2026, 12, 10, 8, 0, tzinfo=UTC)
    rows = []
    for i in range(count):
        row = {
            "timestamp": start + timedelta(minutes=5 * i),
            "temperature": 60.0,
            "vibration": 1.8,
            "voltage": 230.0,
            "current": 9.5,
            "rpm": 1450.0,
            "load": 62.0,
        }
        if i >= count - 4:
            row.update(overrides)
        rows.append(row)
    return pd.DataFrame(rows)


def test_rule_mappings_for_vibration_temp_current_rpm_and_healthy_machine() -> None:
    """Each abnormal channel maps to safety-checked advisory actions; healthy emits none."""
    cfg = default_sensor_config()

    healthy_df = _sample_window()
    assert generate_recommendations_from_telemetry(
        machine_id="M-OK", readings_df=healthy_df, sensor_config=cfg
    ) == []

    vib_recs = generate_recommendations_from_telemetry(
        machine_id="M-VIB", readings_df=_sample_window(vibration=7.2), sensor_config=cfg
    )
    assert len(vib_recs) == 1
    assert vib_recs[0]["rule_code"] == "REC_HIGH_VIBRATION"
    causes_text = " ".join(vib_recs[0]["possible_causes"]).lower()
    assert "bearing" in causes_text and "misalignment" in causes_text and "looseness" in causes_text
    assert vib_recs[0]["safety_notice"] == LOTO_SAFETY_NOTICE
    assert vib_recs[0]["confirmation_status"] == "pending_review"

    temp_recs = generate_recommendations_from_telemetry(
        machine_id="M-TMP", readings_df=_sample_window(temperature=99.0), sensor_config=cfg
    )
    assert temp_recs[0]["rule_code"] == "REC_HIGH_TEMPERATURE"
    assert any("cooling" in c.lower() or "lubrication" in c.lower() for c in temp_recs[0]["possible_causes"])

    cur_recs = generate_recommendations_from_telemetry(
        machine_id="M-CUR", readings_df=_sample_window(current=24.0), sensor_config=cfg
    )
    assert cur_recs[0]["rule_code"] == "REC_ABNORMAL_CURRENT"
    assert cur_recs[0]["safety_notice"] == ELECTRICAL_SAFETY_NOTICE
    assert "energized" in cur_recs[0]["safety_notice"].lower()

    rpm_recs = generate_recommendations_from_telemetry(
        machine_id="M-RPM", readings_df=_sample_window(rpm=1120.0), sensor_config=cfg
    )
    assert rpm_recs[0]["rule_code"] == "REC_ABNORMAL_RPM"
    assert any("drive" in c.lower() for c in rpm_recs[0]["possible_causes"])


def test_multisensor_anomaly_fallback_without_single_limit_breach() -> None:
    """When Isolation Forest flags an active anomaly inside normal static bands, emit triage guidance."""
    df = _sample_window()
    recs = generate_recommendations_from_telemetry(
        machine_id="M-STAT",
        readings_df=df,
        sensor_config=default_sensor_config(),
        anomalies=[{"id": 14, "review_status": "confirmed", "contributing_sensors": []}],
    )
    assert len(recs) == 1
    assert recs[0]["rule_code"] == "REC_MULTISENSOR_ANOMALY"
    assert recs[0]["priority"] == "High"


def test_recommendation_service_upsert_and_technician_confirmation(temp_db_url: str) -> None:
    """Fleet recommendation generation persists cleanly, avoids duplicates, and records sign-off."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    anomaly_service.detect_machine_anomalies("M-101", database_url=temp_db_url)

    first = recommendation_service.generate_fleet_recommendations(
        persist=True, database_url=temp_db_url
    )
    assert first["machines_evaluated"] == 4
    assert first["total_generated"] >= 3
    assert first["persisted_new"] == first["total_generated"]
    assert first["by_machine"]["M-104"] == 0

    # Re-running updates pending recommendations rather than duplicating rows
    second = recommendation_service.generate_fleet_recommendations(
        persist=True, database_url=temp_db_url
    )
    assert second["persisted_new"] == 0
    assert second["updated_existing"] == first["total_generated"]

    listed = recommendation_service.list_recommendations(
        machine_id="M-101", database_url=temp_db_url
    )
    assert listed
    assert listed[0]["anomaly_id"] is not None
    target_id = listed[0]["id"]

    updated = recommendation_service.update_recommendation_confirmation(
        target_id,
        confirmation_status="technician_confirmed",
        technician_name="R. Patel",
        technician_notes="LOTO verified; coolant strainer found partially obstructed.",
        database_url=temp_db_url,
    )
    assert updated["confirmation_status"] == "technician_confirmed"
    assert updated["technician_name"] == "R. Patel"
    assert updated["confirmed_at"] is not None

    with pytest.raises(recommendation_service.RecommendationServiceError, match="Invalid confirmation_status"):
        recommendation_service.update_recommendation_confirmation(
            target_id, confirmation_status="bad_status", database_url=temp_db_url
        )


def test_recommendations_page_empty_and_populated_apptest(
    monkeypatch, temp_db_url: str
) -> None:
    """Maintenance Recommendations page handles empty DB and interactive generation cleanly."""
    monkeypatch.setenv("DATABASE_URL", temp_db_url)
    page_path = str(BASE_DIR / "dashboard" / "pages" / "recommendations.py")

    at_empty = AppTest.from_file(page_path, default_timeout=15).run()
    assert not at_empty.exception
    assert any("Maintenance Recommendations" in t.value for t in at_empty.title)
    assert any("No registered machines" in i.value for i in at_empty.info)

    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    at_seeded = AppTest.from_file(page_path, default_timeout=20).run()
    assert not at_seeded.exception
    assert any("Lockout/Tagout" in w.value for w in at_seeded.warning)

    gen_btn = next(b for b in at_seeded.button if "Generate / Refresh" in b.label)
    at_seeded = gen_btn.click().run()
    assert not at_seeded.exception
    assert any("Evaluated 4 machine" in s.value for s in at_seeded.success)
    assert len(at_seeded.expander) >= 3
