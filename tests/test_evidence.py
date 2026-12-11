"""Tests for structured evidence extraction and audited case persistence (Issue #16)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from src.forensics.evidence import (
    extract_anomaly_evidence,
    extract_threshold_evidence,
)
from src.services import anomaly_service, investigation_service, monitoring_service
from src.services.investigation_service import InvestigationServiceError


def test_pure_evidence_extractors_return_structured_dicts() -> None:
    """Threshold and anomaly extractors preserve IDs, timestamps, and stances."""
    ts = datetime(2026, 12, 1, 18, 0, tzinfo=UTC)
    df = pd.DataFrame(
        {
            "reading_id": [101],
            "timestamp": [ts],
            "temperature": [95.0],
            "voltage": [190.0],
        }
    )
    t_items = extract_threshold_evidence(df)
    assert len(t_items) == 2
    assert {i["sensor"] for i in t_items} == {"temperature", "voltage"}
    assert all(i["reading_id"] == 101 and i["stance"] == "supporting" for i in t_items)

    a_items = extract_anomaly_evidence(
        [
            {
                "id": 7,
                "reading_id": 101,
                "timestamp": ts,
                "anomaly_score": -0.22,
                "detector_version": "iforest-1.0",
                "review_status": "false_positive",
            }
        ]
    )
    assert len(a_items) == 1
    assert a_items[0]["stance"] == "contradicting"
    assert a_items[0]["anomaly_id"] == 7


def test_attach_evidence_persistence_fk_integrity_and_auto_extract(
    temp_db_url: str, tmp_path
) -> None:
    """Evidence links to readings/anomalies, persists, and auto-extracts idempotently."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    anomaly_service.detect_machine_anomalies(
        "M-101",
        train_ratio=0.55,
        random_seed=42,
        database_url=temp_db_url,
        models_dir=tmp_path,
    )
    mon = monitoring_service.get_monitoring_payload("M-101", database_url=temp_db_url)
    start = mon["readings_df"]["timestamp"].min().to_pydatetime()
    end = mon["readings_df"]["timestamp"].max().to_pydatetime()

    case = investigation_service.create_case(
        machine_id="M-101",
        title="M-101 Evidence Test",
        incident_start=start,
        incident_end=end,
        database_url=temp_db_url,
    )

    ext1 = investigation_service.auto_extract_window_evidence(
        case["id"], database_url=temp_db_url
    )
    assert ext1["evidence_added"] > 0

    # Re-running extraction is idempotent
    ext2 = investigation_service.auto_extract_window_evidence(
        case["id"], database_url=temp_db_url
    )
    assert ext2["evidence_added"] == 0

    candidates = investigation_service.get_case_window_candidates(
        case["id"], database_url=temp_db_url
    )
    first_reading_id = candidates["readings"][0]["id"]
    first_anom_id = candidates["anomalies"][0]["id"]

    manual = investigation_service.attach_evidence(
        case["id"],
        evidence_type="manual_note",
        stance="contradicting",
        reading_id=first_reading_id,
        anomaly_id=first_anom_id,
        description="Ambient room temperature was normal.",
        created_by="anushka",
        database_url=temp_db_url,
    )
    assert manual["created_by"] == "anushka"

    listed = investigation_service.list_case_evidence(
        case["id"], database_url=temp_db_url
    )
    assert any(e["id"] == manual["id"] and e["source_timestamp"] != "-" for e in listed)

    with pytest.raises(InvestigationServiceError):
        investigation_service.attach_evidence(
            case["id"],
            evidence_type="manual_note",
            stance="supporting",
            reading_id=999999,
            description="Invalid FK",
            database_url=temp_db_url,
        )

    investigation_service.remove_evidence(manual["id"], database_url=temp_db_url)
    listed_after = investigation_service.list_case_evidence(
        case["id"], database_url=temp_db_url
    )
    assert all(e["id"] != manual["id"] for e in listed_after)
    assert start < end + timedelta(seconds=1)
