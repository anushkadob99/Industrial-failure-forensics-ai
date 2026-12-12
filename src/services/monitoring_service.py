"""Monitoring and Fleet Overview service functions."""

from __future__ import annotations

import threading
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from src.config import SENSOR_COLUMNS
from src.data.sample_data import seed_demo_data
from src.data.synthetic_generator import SYNTHETIC_SOURCE_LABEL, default_sensor_config
from src.database import repository as repo
from src.database.connection import get_engine, get_session, init_db
from src.database.models import Base
from src.utils.freshness import assess_data_quality, classify_freshness

_SEED_LOCK = threading.RLock()


class MonitoringServiceError(Exception):
    """Raised when monitoring data cannot be initialized or queried."""


def ensure_database_initialized(database_url: str | None = None) -> None:
    """Initialize SQLite tables safely on app startup."""
    try:
        init_db(database_url=database_url)
    except (SQLAlchemyError, RuntimeError, OSError, ValueError) as exc:
        raise MonitoringServiceError(f"Database initialization failed: {exc}") from exc


def ensure_database_ready(
    *, auto_seed: bool = False, database_url: str | None = None
) -> None:
    """Initialize schema and optionally seed synthetic demo data atomically."""
    ensure_database_initialized(database_url=database_url)
    if not auto_seed:
        return
    try:
        with _SEED_LOCK, get_session(database_url=database_url) as session:
            if not repo.list_machines(session):
                seed_demo_data(session)
    except (SQLAlchemyError, repo.RepositoryError, RuntimeError, OSError, ValueError) as exc:
        raise MonitoringServiceError(f"Database initialization failed: {exc}") from exc


def seed_synthetic_demo_dataset(
    database_url: str | None = None,
) -> dict[str, Any]:
    """Seed labeled synthetic demo machines and readings idempotently."""
    try:
        with _SEED_LOCK:
            init_db(database_url=database_url)
            with get_session(database_url=database_url) as session:
                return seed_demo_data(session)
    except (SQLAlchemyError, repo.RepositoryError, RuntimeError, OSError, ValueError) as exc:
        raise MonitoringServiceError(f"Failed to seed demo data: {exc}") from exc


def compute_freshness_status(
    latest_ts: datetime | None,
    *,
    reference_time: datetime | None = None,
) -> str:
    """Classify dataset freshness as LIVE, RECENT, STALE, or NO DATA."""
    return classify_freshness(latest_ts, reference_time=reference_time)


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


def get_machine_data_quality(
    machine_id: str,
    *,
    database_url: str | None = None,
    reference_time: datetime | None = None,
) -> dict[str, Any]:
    """Compute stored sensor data quality and freshness metrics for a machine."""
    df = get_recent_sensor_summary(
        machine_id, limit=0, database_url=database_url
    )
    report = assess_data_quality(df, reference_time=reference_time)
    report["machine_id"] = machine_id
    return report


def _machine_to_dict(machine: Any) -> dict[str, Any]:
    """Serialize a Machine ORM object into a UI-friendly dictionary."""
    return {
        "machine_id": machine.machine_id,
        "name": machine.name,
        "machine_type": machine.machine_type,
        "location": machine.location or "",
        "installation_date": (
            machine.installation_date.isoformat()
            if machine.installation_date is not None
            else ""
        ),
        "sensor_config": machine.sensor_config_json or default_sensor_config(),
        "notes": machine.notes or "",
        "enabled": machine.enabled,
        "created_at": machine.created_at.isoformat(),
    }


def list_registered_machines(
    *,
    enabled_only: bool = False,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Return registered machines ordered by machine_id."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machines = repo.list_machines(session, enabled_only=enabled_only)
            return [_machine_to_dict(m) for m in machines]
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise MonitoringServiceError(f"Failed to list machines: {exc}") from exc


def register_machine(
    *,
    machine_id: str,
    name: str,
    machine_type: str,
    location: str | None = None,
    installation_date: date | None = None,
    sensor_config_json: dict[str, Any] | None = None,
    notes: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Register a new machine with illustrative sensor thresholds."""
    if not machine_id.strip() or not name.strip() or not machine_type.strip():
        raise MonitoringServiceError(
            "machine_id, name, and machine_type are required."
        )
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machine = repo.create_machine(
                session,
                machine_id=machine_id.strip(),
                name=name.strip(),
                machine_type=machine_type.strip(),
                location=location.strip() if location else None,
                installation_date=installation_date,
                sensor_config_json=sensor_config_json or default_sensor_config(),
                notes=notes,
                enabled=True,
            )
            return _machine_to_dict(machine)
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise MonitoringServiceError(f"Failed to register machine: {exc}") from exc


def update_registered_machine(
    machine_id: str,
    *,
    name: str | None = None,
    machine_type: str | None = None,
    location: str | None = None,
    installation_date: date | None = None,
    sensor_config_json: dict[str, Any] | None = None,
    notes: str | None = None,
    enabled: bool | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Update metadata, thresholds, or enabled/archived status of a machine."""
    updates: dict[str, Any] = {}
    if name is not None:
        if not name.strip():
            raise MonitoringServiceError("Machine name cannot be blank.")
        updates["name"] = name.strip()
    if machine_type is not None:
        if not machine_type.strip():
            raise MonitoringServiceError("Machine type cannot be blank.")
        updates["machine_type"] = machine_type.strip()
    if location is not None:
        updates["location"] = location.strip() or None
    if installation_date is not None:
        updates["installation_date"] = installation_date
    if sensor_config_json is not None:
        updates["sensor_config_json"] = sensor_config_json
    if notes is not None:
        updates["notes"] = notes
    if enabled is not None:
        updates["enabled"] = enabled

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machine = repo.update_machine(session, machine_id, **updates)
            return _machine_to_dict(machine)
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise MonitoringServiceError(
            f"Failed to update machine '{machine_id}': {exc}"
        ) from exc


def add_maintenance_event(
    *,
    machine_id: str,
    event_date: datetime,
    action: str,
    notes: str | None = None,
    downtime_minutes: float = 0.0,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Record a maintenance event marker for a registered machine."""
    if not action.strip():
        raise MonitoringServiceError("Maintenance action description is required.")
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            rec = repo.create_maintenance_record(
                session,
                machine_id=machine_id,
                event_date=event_date,
                action=action.strip(),
                notes=notes,
                downtime_minutes=downtime_minutes,
            )
            return {
                "id": rec.id,
                "machine_id": rec.machine_id,
                "event_date": rec.event_date,
                "action": rec.action,
                "downtime_minutes": rec.downtime_minutes,
            }
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise MonitoringServiceError(
            f"Failed to record maintenance event: {exc}"
        ) from exc


def get_monitoring_payload(
    machine_id: str,
    *,
    start_ts: datetime | None = None,
    end_ts: datetime | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Return sensor time series, freshness, anomalies, and event markers."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machine = repo.get_machine(session, machine_id)
            if machine is None:
                raise MonitoringServiceError(f"Machine '{machine_id}' not found.")

            readings = repo.list_sensor_readings(
                session,
                machine_id=machine_id,
                start_ts=start_ts,
                end_ts=end_ts,
            )
            anomalies = repo.list_anomalies(
                session,
                machine_id=machine_id,
                start_ts=start_ts,
                end_ts=end_ts,
                only_flagged=True,
            )
            maintenance = repo.list_maintenance_records(
                session,
                machine_id=machine_id,
                start_ts=start_ts,
                end_ts=end_ts,
            )
            imports = repo.list_data_imports(session)
            import_sources = {imp.id: imp.source_label for imp in imports}
            latest_global = repo.get_latest_reading_timestamp(
                session, machine_id=machine_id
            )
    except MonitoringServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise MonitoringServiceError(
            f"Failed to load monitoring data for '{machine_id}': {exc}"
        ) from exc

    readings_df = pd.DataFrame(
        [
            {
                "timestamp": (
                    r.timestamp.replace(tzinfo=UTC)
                    if r.timestamp.tzinfo is None
                    else r.timestamp.astimezone(UTC)
                ),
                "device_channel": r.device_channel,
                "temperature": r.temperature,
                "vibration": r.vibration,
                "voltage": r.voltage,
                "current": r.current,
                "rpm": r.rpm,
                "load": r.load,
                "failure_label": r.failure_label,
                "quality_flag": r.quality_flag,
                "source_label": import_sources.get(r.import_id, "unknown"),
            }
            for r in readings
        ]
    )

    anomalies_df = pd.DataFrame(
        [
            {
                "id": a.id,
                "timestamp": (
                    a.timestamp.replace(tzinfo=UTC)
                    if a.timestamp.tzinfo is None
                    else a.timestamp.astimezone(UTC)
                ),
                "anomaly_score": a.anomaly_score,
                "detector_version": a.detector_version,
                "review_status": a.review_status,
            }
            for a in anomalies
        ]
    )

    maintenance_df = pd.DataFrame(
        [
            {
                "id": m.id,
                "event_date": (
                    m.event_date.replace(tzinfo=UTC)
                    if m.event_date.tzinfo is None
                    else m.event_date.astimezone(UTC)
                ),
                "action": m.action,
                "downtime_minutes": m.downtime_minutes,
            }
            for m in maintenance
        ]
    )

    available_sensors = [
        s
        for s in SENSOR_COLUMNS
        if s in readings_df.columns and readings_df[s].notna().any()
    ]
    source_labels = (
        sorted(readings_df["source_label"].dropna().unique().tolist())
        if not readings_df.empty
        else []
    )

    return {
        "machine": _machine_to_dict(machine),
        "readings_df": readings_df,
        "anomalies_df": anomalies_df,
        "maintenance_df": maintenance_df,
        "available_sensors": available_sensors,
        "latest_timestamp": latest_global,
        "freshness_status": compute_freshness_status(latest_global),
        "source_labels": source_labels,
        "contains_synthetic_data": SYNTHETIC_SOURCE_LABEL in source_labels,
    }


def reset_demo_database(
    *, reseed: bool = True, database_url: str | None = None
) -> dict[str, Any]:
    """Reset all SQLite tables and optionally re-seed the synthetic demo dataset."""
    try:
        with _SEED_LOCK:
            engine = get_engine(database_url=database_url)
            Base.metadata.drop_all(bind=engine)
            init_db(engine=engine)
            if reseed:
                summary = seed_synthetic_demo_dataset(database_url=database_url)
                summary["reset_completed"] = True
                summary["reseeded"] = True
                return summary
            return {"reset_completed": True, "reseeded": False}
    except (SQLAlchemyError, repo.RepositoryError, RuntimeError, OSError, ValueError) as exc:
        raise MonitoringServiceError(f"Failed to reset demo database: {exc}") from exc
