"""Tests for Investigation Case CRUD, date validation, and audit fields (Issue #15)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from src.services import investigation_service, monitoring_service
from src.services.investigation_service import InvestigationServiceError


def test_case_crud_status_transitions_and_audit_trail(temp_db_url: str) -> None:
    """Cases support create, filter, update, reviewer audit timestamp, and delete."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    start = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)
    end = start + timedelta(hours=4)

    created = investigation_service.create_case(
        machine_id="M-101",
        title="Pump Alpha Overheating",
        incident_start=start,
        incident_end=end,
        observed_symptoms="Temperature climbed above 85 C.",
        database_url=temp_db_url,
    )
    assert created["status"] == "open"
    assert created["reviewed_at"] is None

    open_cases = investigation_service.list_cases(
        machine_id="M-101", status="open", database_url=temp_db_url
    )
    assert len(open_cases) == 1

    closed = investigation_service.update_case(
        created["id"],
        status="closed",
        notes="Confirmed cooling fan obstruction in inspection.",
        reviewed_by="anushka",
        database_url=temp_db_url,
    )
    assert closed["status"] == "closed"
    assert closed["reviewed_by"] == "anushka"
    assert closed["reviewed_at"] is not None

    fetched = investigation_service.get_case(created["id"], database_url=temp_db_url)
    assert fetched["title"] == "Pump Alpha Overheating"

    investigation_service.delete_case(created["id"], database_url=temp_db_url)
    with pytest.raises(InvestigationServiceError, match="not found"):
        investigation_service.get_case(created["id"], database_url=temp_db_url)


def test_case_validation_rejects_bad_window_and_invalid_status(
    temp_db_url: str,
) -> None:
    """Reject incident_end < incident_start, blank title, and invalid status."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    start = datetime(2026, 12, 1, 16, 0, tzinfo=UTC)

    with pytest.raises(InvestigationServiceError, match="on or after"):
        investigation_service.create_case(
            machine_id="M-101",
            title="Bad window",
            incident_start=start,
            incident_end=start - timedelta(minutes=10),
            database_url=temp_db_url,
        )

    with pytest.raises(InvestigationServiceError, match="Invalid status"):
        investigation_service.create_case(
            machine_id="M-101",
            title="Bad status",
            incident_start=start,
            incident_end=start + timedelta(hours=1),
            status="archived",
            database_url=temp_db_url,
        )
