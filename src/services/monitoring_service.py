"""Monitoring and Fleet Overview service functions."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from src.config import LIVE_MAX_AGE_MINUTES, RECENT_MAX_AGE_HOURS
from src.data.sample_data import seed_demo_data
from src.data.synthetic_generator import SYNTHETIC_SOURCE_LABEL
from src.database import repository as repo
from src.database.connection import get_session, init_db


class MonitoringServiceError(Exception):
    """Raised when monitoring data cannot be initialized or queried."""


def ensure_database_initialized(database_url: str | None = None) -> None:
    """Initialize SQLite tables safely on app startup."""
    try:
        init_db(database_url=database_url)
    except (SQLAlchemyError, OSError, ValueError) as exc:
        raise MonitoringServiceError(f"Database initialization failed: {exc}") from exc


def seed_synthetic_demo_dataset(
    database_url: str | None = None,
) -> dict[str, Any]:
    """Seed labeled synthetic demo machines and readings idempotently."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            return seed_demo_data(session)
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise MonitoringServiceError(f"Failed to seed demo data: {exc}") from exc


def compute_freshness_status(
    latest_ts: datetime | None,
    *,
    reference_time: datetime | None = None,
) -> str:
    """Classify dataset freshness as LIVE, RECENT, STALE, or NO DATA."""
    if latest_ts is None:
        return "NO DATA"
    now = reference_time or datetime.now(UTC)
    ts_utc = (
        latest_ts.replace(tzinfo=UTC)
        if latest_ts.tzinfo is None
        else latest_ts.astimezone(UTC)
    )
    age = now - ts_utc
    if age < timedelta(0):
        # Future-dated timestamps relative to clock are treated as STALE/unverified
        return "STALE"
    if age <= timedelta(minutes=LIVE_MAX_AGE_MINUTES):
        return "LIVE"
    if age <= timedelta(hours=RECENT_MAX_AGE_HOURS):
        return "RECENT"
    return "STALE"


def get_fleet_overview(database_url: str | None = None) -> dict[str, Any]:
    """Aggregate fleet status, freshness, imports, and per-machine summary."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machines = repo.list_machines(session)
            imports = repo.list_data_imports(session)
            investigations = repo.list_investigations(session)
            anomalies = repo.list_anomalies(session, only_flagged=True)
            latest_global_ts = repo.get_latest_reading_timestamp(session)

            machine_rows: list[dict[str, Any]] = []
            machines_with_readings = 0
            for machine in machines:
                count = repo.count_sensor_readings(
                    session, machine_id=machine.machine_id
                )
                if count > 0:
                    machines_with_readings += 1
                m_latest = repo.get_latest_reading_timestamp(
                    session, machine_id=machine.machine_id
                )
                machine_rows.append(
                    {
                        "machine_id": machine.machine_id,
                        "name": machine.name,
                        "machine_type": machine.machine_type,
                        "location": machine.location or "-",
                        "status": "Enabled" if machine.enabled else "Archived",
                        "reading_count": count,
                        "latest_timestamp": (
                            m_latest.isoformat()
                            if m_latest is not None
                            else "No readings"
                        ),
                        "freshness": compute_freshness_status(m_latest),
                    }
                )

            active_investigations = sum(
                1 for inv in investigations if inv.status in {"open", "in_review"}
            )
            latest_import = imports[0] if imports else None
            contains_synthetic = any(
                imp.source_label == SYNTHETIC_SOURCE_LABEL for imp in imports
            )

            return {
                "total_machines": len(machines),
                "enabled_machines": sum(1 for m in machines if m.enabled),
                "machines_with_readings": machines_with_readings,
                "active_investigations": active_investigations,
                "recorded_incidents": len(investigations),
                "recent_anomalies": len(anomalies),
                "latest_reading_ts": latest_global_ts,
                "freshness_status": compute_freshness_status(latest_global_ts),
                "latest_import": (
                    {
                        "filename": latest_import.filename,
                        "source_label": latest_import.source_label,
                        "accepted_rows": latest_import.accepted_rows,
                        "imported_at": latest_import.imported_at.isoformat(),
                    }
                    if latest_import is not None
                    else None
                ),
                "contains_synthetic_data": contains_synthetic,
                "machine_rows": machine_rows,
            }
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise MonitoringServiceError(f"Failed to query fleet overview: {exc}") from exc


def get_recent_sensor_summary(
    machine_id: str,
    *,
    limit: int = 120,
    database_url: str | None = None,
) -> pd.DataFrame:
    """Return chronological recent sensor readings for one machine as a DataFrame."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            readings = repo.list_sensor_readings(session, machine_id=machine_id)
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise MonitoringServiceError(
            f"Failed to load sensor readings for '{machine_id}': {exc}"
        ) from exc
    if not readings:
        return pd.DataFrame()
    recent = readings[-limit:] if limit > 0 else readings
    return pd.DataFrame(
        [
            {
                "timestamp": r.timestamp,
                "temperature": r.temperature,
                "vibration": r.vibration,
                "voltage": r.voltage,
                "current": r.current,
                "rpm": r.rpm,
                "load": r.load,
                "failure_label": r.failure_label,
                "quality_flag": r.quality_flag,
            }
            for r in recent
        ]
    )
