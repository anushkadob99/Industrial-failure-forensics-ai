"""Tests for machine registry and sensor monitoring service functions (Issue #11)."""

from __future__ import annotations

from datetime import timedelta

import pytest

from src.services import monitoring_service
from src.services.monitoring_service import MonitoringServiceError


def test_machine_registry_crud_and_archive_service(temp_db_url: str) -> None:
    """Machines can be registered, listed, updated, and archived via service."""
    created = monitoring_service.register_machine(
        machine_id="M-701",
        name="Blower Unit 1",
        machine_type="Blower",
        location="Bay 3",
        database_url=temp_db_url,
    )
    assert created["enabled"] is True

    with pytest.raises(MonitoringServiceError):
        monitoring_service.register_machine(
            machine_id="M-701",
            name="Dup",
            machine_type="Blower",
            database_url=temp_db_url,
        )

    updated = monitoring_service.update_registered_machine(
        "M-701",
        location="Bay 4",
        enabled=False,
        database_url=temp_db_url,
    )
    assert updated["location"] == "Bay 4"
    assert updated["enabled"] is False
    assert monitoring_service.list_registered_machines(
        enabled_only=True, database_url=temp_db_url
    ) == []
    assert len(monitoring_service.list_registered_machines(database_url=temp_db_url)) == 1


def test_monitoring_payload_date_filters_and_maintenance_markers(
    temp_db_url: str,
) -> None:
    """Monitoring payload filters by date window and attaches maintenance markers."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    full = monitoring_service.get_monitoring_payload("M-101", database_url=temp_db_url)
    assert len(full["readings_df"]) == 180
    assert full["freshness_status"] == "STALE"
    assert full["contains_synthetic_data"] is True
    assert len(full["available_sensors"]) == 6

    start = full["readings_df"]["timestamp"].min().to_pydatetime()
    end = start + timedelta(minutes=30)
    monitoring_service.add_maintenance_event(
        machine_id="M-101",
        event_date=start + timedelta(minutes=15),
        action="Sensor calibration check",
        database_url=temp_db_url,
    )

    windowed = monitoring_service.get_monitoring_payload(
        "M-101", start_ts=start, end_ts=end, database_url=temp_db_url
    )
    assert len(windowed["readings_df"]) == 7
    assert len(windowed["maintenance_df"]) == 1

    with pytest.raises(MonitoringServiceError, match="not found"):
        monitoring_service.get_monitoring_payload(
            "MISSING-999", database_url=temp_db_url
        )
