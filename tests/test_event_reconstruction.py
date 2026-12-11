"""Tests for chronological event reconstruction, gaps, and audited manual edits (Issue #18)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from src.forensics.event_reconstruction import reconstruct_event_timeline
from src.services import investigation_service, monitoring_service


def test_reconstruct_timeline_chronological_order_and_gaps() -> None:
    """Timeline orders baseline, deviation, escalation, anomaly, gaps, and recovery."""
    base = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    df = pd.DataFrame(
        {
            "timestamp": [base + timedelta(minutes=5 * i) for i in range(10)],
            "temperature": [58.0, 58.5, 58.2, 58.1, 72.0, 88.0, 91.0, 93.0, 95.0, 96.0],
        }
    )
    tl = reconstruct_event_timeline(
        df,
        anomalies=[
            {
                "id": 12,
                "timestamp": base + timedelta(minutes=30),
                "anomaly_score": -0.25,
                "detector_version": "iforest-1.0",
                "review_status": "confirmed",
            }
        ],
        maintenance_records=[
            {
                "id": 3,
                "event_date": base + timedelta(minutes=60),
                "action": "Cleared cooling intake",
                "downtime_minutes": 20,
            }
        ],
        data_quality={
            "time_gaps": [
                {
                    "start": (base + timedelta(minutes=22)).isoformat(),
                    "end": (base + timedelta(minutes=35)).isoformat(),
                    "duration_seconds": 780.0,
                }
            ]
        },
        incident_start=base,
        incident_end=base + timedelta(minutes=45),
    )

    events = tl["events"]
    stages = [e["stage"] for e in events]
    assert "baseline" in stages
    assert "first_deviation" in stages
    assert "escalation" in stages
    assert "alarm_anomaly" in stages
    assert "data_gap" in stages
    assert "stoppage_incident" in stages
    assert "recovery_maintenance" in stages
    assert tl["gap_count"] == 1
    assert [e["timestamp"] for e in events] == sorted(e["timestamp"] for e in events)


def test_manual_timeline_event_add_and_edit_preserves_audit_trail(
    temp_db_url: str,
) -> None:
    """Adding and editing a manual timeline event records who and when modified."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    mon = monitoring_service.get_monitoring_payload("M-101", database_url=temp_db_url)
    start = mon["readings_df"]["timestamp"].min().to_pydatetime()
    end = mon["readings_df"]["timestamp"].max().to_pydatetime()

    case = investigation_service.create_case(
        machine_id="M-101",
        title="M-101 Timeline Case",
        incident_start=start,
        incident_end=end,
        database_url=temp_db_url,
    )

    added = investigation_service.add_or_update_timeline_event(
        case["id"],
        event_time=start + timedelta(minutes=30),
        stage="manual_observation",
        description="Operator noticed warm housing.",
        edited_by="operator_a",
        database_url=temp_db_url,
    )
    assert len(added["audit_log"]) == 1
    assert added["audit_log"][0]["edited_by"] == "operator_a"

    edited = investigation_service.add_or_update_timeline_event(
        case["id"],
        event_time=start + timedelta(minutes=35),
        stage="stoppage_incident",
        description="Operator triggered manual stop.",
        edited_by="engineer_b",
        existing_evidence_id=added["id"],
        database_url=temp_db_url,
    )
    assert len(edited["audit_log"]) == 2
    assert [e["edited_by"] for e in edited["audit_log"]] == [
        "operator_a",
        "engineer_b",
    ]

    tl = investigation_service.get_case_timeline(case["id"], database_url=temp_db_url)
    manual_entries = [e for e in tl["events"] if e.get("evidence_id") == added["id"]]
    assert len(manual_entries) == 1
    assert "engineer_b" in manual_entries[0]["audit_info"]
