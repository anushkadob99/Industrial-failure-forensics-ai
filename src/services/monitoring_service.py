"""Monitoring and Fleet Overview service functions."""

from __future__ import annotations

import threading
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS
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


def _normalize_utc(dt: datetime | None) -> datetime | None:
    """Normalize optional datetime to timezone-aware UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def evaluate_reading_thresholds(
    reading_values: dict[str, Any] | None,
    sensor_config: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate sensor channels in a reading against configured illustrative bounds.

    Returns `(channel_statuses, exceeded_sensors)` without altering persisted rows.
    """
    cfg = sensor_config if isinstance(sensor_config, dict) else {}
    channel_statuses: list[dict[str, Any]] = []
    exceeded_sensors: list[dict[str, Any]] = []

    for sensor in SENSOR_COLUMNS:
        spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
        entry = cfg.get(sensor) if isinstance(cfg.get(sensor), dict) else {}
        unit = str(entry.get("unit") or spec.unit)
        warn_low = entry.get("warn_low", spec.warn_low)
        warn_high = entry.get("warn_high", spec.warn_high)

        raw_val = reading_values.get(sensor) if isinstance(reading_values, dict) else None
        val: float | None
        try:
            val = None if raw_val is None or pd.isna(raw_val) else float(raw_val)
        except (TypeError, ValueError):
            val = None

        status = "missing"
        breach_bound: str | None = None
        breach_limit: float | None = None
        if val is not None:
            status = "normal"
            if warn_high is not None and val > float(warn_high):
                status = "warning"
                breach_bound = "warn_high"
                breach_limit = float(warn_high)
            elif warn_low is not None and val < float(warn_low):
                status = "warning"
                breach_bound = "warn_low"
                breach_limit = float(warn_low)

        if breach_bound is not None and breach_limit is not None and val is not None:
            exceeded_sensors.append(
                {
                    "sensor": sensor,
                    "value": round(val, 3),
                    "bound": breach_bound,
                    "limit": round(breach_limit, 3),
                    "unit": unit,
                }
            )

        channel_statuses.append(
            {
                "sensor": sensor,
                "value": round(val, 3) if val is not None else None,
                "unit": unit,
                "warn_low": float(warn_low) if warn_low is not None else None,
                "warn_high": float(warn_high) if warn_high is not None else None,
                "status": status,
                "breach_bound": breach_bound,
            }
        )

    return channel_statuses, exceeded_sensors


def classify_machine_health(
    *,
    latest_reading: dict[str, Any] | None,
    sensor_config: dict[str, Any] | None = None,
    reading_count: int = 0,
    unreviewed_anomaly_count: int = 0,
    confirmed_anomaly_count: int = 0,
    open_investigation_count: int = 0,
) -> dict[str, Any]:
    """Deterministically classify machine health as Critical, Warning, Healthy, or No Data."""
    if reading_count <= 0 or latest_reading is None:
        return {
            "health_status": "No Data",
            "exceeded_sensors": [],
            "channel_statuses": evaluate_reading_thresholds(None, sensor_config)[0],
            "reason": "No sensor readings recorded yet.",
        }

    channel_statuses, exceeded = evaluate_reading_thresholds(latest_reading, sensor_config)
    if all(ch["value"] is None for ch in channel_statuses):
        return {
            "health_status": "No Data",
            "exceeded_sensors": [],
            "channel_statuses": channel_statuses,
            "reason": "Latest record contains no populated numeric sensor values.",
        }

    reasons: list[str] = []
    if exceeded:
        exceed_desc = ", ".join(
            f"{e['sensor']}={e['value']} {e['unit']} ({e['bound']} {e['limit']})"
            for e in exceeded
        )
        reasons.append(f"Threshold exceedance: {exceed_desc}")
    if confirmed_anomaly_count > 0:
        reasons.append(f"{confirmed_anomaly_count} confirmed anomaly(ies)")
    if unreviewed_anomaly_count > 0:
        reasons.append(f"{unreviewed_anomaly_count} unreviewed statistical anomaly(ies)")
    if open_investigation_count > 0:
        reasons.append(f"{open_investigation_count} active investigation(s)")

    is_critical = (
        confirmed_anomaly_count > 0
        or len(exceeded) >= 2
        or (
            len(exceeded) >= 1
            and (unreviewed_anomaly_count > 0 or open_investigation_count > 0)
        )
        or (open_investigation_count > 0 and unreviewed_anomaly_count > 0)
    )
    if is_critical:
        status = "Critical"
    elif exceeded or unreviewed_anomaly_count > 0 or open_investigation_count > 0:
        status = "Warning"
    else:
        status = "Healthy"
        reasons.append("Latest sensor values within configured bounds with no active alerts.")

    return {
        "health_status": status,
        "exceeded_sensors": exceeded,
        "channel_statuses": channel_statuses,
        "reason": "; ".join(reasons),
    }


def _reading_to_dict(reading: Any) -> dict[str, Any]:
    """Convert a SensorReading ORM row into a channel dictionary."""
    return {
        "id": reading.id,
        "timestamp": _normalize_utc(reading.timestamp),
        "temperature": reading.temperature,
        "vibration": reading.vibration,
        "voltage": reading.voltage,
        "current": reading.current,
        "rpm": reading.rpm,
        "load": reading.load,
        "failure_label": reading.failure_label,
        "quality_flag": reading.quality_flag,
    }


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

            inv_by_machine: dict[str, int] = {}
            for inv in investigations:
                if inv.status in {"open", "in_review"}:
                    inv_by_machine[inv.machine_id] = inv_by_machine.get(inv.machine_id, 0) + 1

            unrev_by_machine: dict[str, int] = {}
            conf_by_machine: dict[str, int] = {}
            for anom in anomalies:
                if anom.review_status == "unreviewed":
                    unrev_by_machine[anom.machine_id] = (
                        unrev_by_machine.get(anom.machine_id, 0) + 1
                    )
                elif anom.review_status == "confirmed":
                    conf_by_machine[anom.machine_id] = (
                        conf_by_machine.get(anom.machine_id, 0) + 1
                    )

            health_counts: dict[str, int] = {
                "Healthy": 0,
                "Warning": 0,
                "Critical": 0,
                "No Data": 0,
            }
            machine_rows: list[dict[str, Any]] = []
            machines_with_readings = 0
            for machine in machines:
                readings = repo.list_sensor_readings(
                    session, machine_id=machine.machine_id
                )
                count = len(readings)
                if count > 0:
                    machines_with_readings += 1
                latest_obj = readings[-1] if readings else None
                m_latest = _normalize_utc(latest_obj.timestamp) if latest_obj else None
                health = classify_machine_health(
                    latest_reading=_reading_to_dict(latest_obj) if latest_obj else None,
                    sensor_config=machine.sensor_config_json,
                    reading_count=count,
                    unreviewed_anomaly_count=unrev_by_machine.get(machine.machine_id, 0),
                    confirmed_anomaly_count=conf_by_machine.get(machine.machine_id, 0),
                    open_investigation_count=inv_by_machine.get(machine.machine_id, 0),
                )
                health_counts[health["health_status"]] = (
                    health_counts.get(health["health_status"], 0) + 1
                )
                machine_rows.append(
                    {
                        "machine_id": machine.machine_id,
                        "name": machine.name,
                        "machine_type": machine.machine_type,
                        "location": machine.location or "-",
                        "status": "Enabled" if machine.enabled else "Archived",
                        "health_status": health["health_status"],
                        "health_reason": health["reason"],
                        "reading_count": count,
                        "unreviewed_anomalies": unrev_by_machine.get(machine.machine_id, 0),
                        "open_investigations": inv_by_machine.get(machine.machine_id, 0),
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
                "healthy_machines": health_counts["Healthy"],
                "warning_machines": health_counts["Warning"],
                "critical_machines": health_counts["Critical"],
                "no_data_machines": health_counts["No Data"],
                "health_distribution": health_counts,
                "machines_with_readings": machines_with_readings,
                "active_investigations": active_investigations,
                "recorded_incidents": len(investigations),
                "recent_anomalies": len(anomalies),
                "unreviewed_anomalies": sum(unrev_by_machine.values()),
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


def get_recent_fleet_events(
    *,
    limit: int = 20,
    machine_id: str | None = None,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Aggregate recent flagged anomalies, investigations, and maintenance events."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            anomalies = repo.list_anomalies(
                session, machine_id=machine_id, only_flagged=True
            )
            investigations = repo.list_investigations(session, machine_id=machine_id)
            maintenance = repo.list_maintenance_records(session, machine_id=machine_id)
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise MonitoringServiceError(f"Failed to load fleet events: {exc}") from exc

    events: list[dict[str, Any]] = []
    for a in anomalies:
        ts = _normalize_utc(a.timestamp)
        events.append(
            {
                "timestamp": ts,
                "machine_id": a.machine_id,
                "event_type": "Anomaly",
                "status": a.review_status,
                "summary": (
                    f"Isolation Forest score={a.anomaly_score:.4f}"
                    + (f" ({a.reviewer_notes})" if a.reviewer_notes else "")
                ),
                "is_model_prediction": True,
            }
        )
    for inv in investigations:
        ts = _normalize_utc(inv.incident_start)
        events.append(
            {
                "timestamp": ts,
                "machine_id": inv.machine_id,
                "event_type": "Investigation",
                "status": inv.status,
                "summary": f"Case #{inv.id}: {inv.title}",
                "is_model_prediction": False,
            }
        )
    for m in maintenance:
        ts = _normalize_utc(m.event_date)
        events.append(
            {
                "timestamp": ts,
                "machine_id": m.machine_id,
                "event_type": "Maintenance",
                "status": f"{m.downtime_minutes:.0f} min downtime",
                "summary": m.action,
                "is_model_prediction": False,
            }
        )

    events.sort(
        key=lambda item: item["timestamp"] or datetime.min.replace(tzinfo=UTC),
        reverse=True,
    )
    return events[: max(0, int(limit))]


def get_machine_health_detail(
    machine_id: str,
    *,
    history_limit: int = 240,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Return latest sensor state, warning checks, trends, and machine history."""
    if not machine_id or not machine_id.strip():
        raise MonitoringServiceError("machine_id is required.")

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machine = repo.get_machine(session, machine_id.strip())
            if machine is None:
                raise MonitoringServiceError(f"Machine '{machine_id}' not found.")

            readings = repo.list_sensor_readings(session, machine_id=machine.machine_id)
            anomalies = repo.list_anomalies(
                session, machine_id=machine.machine_id, only_flagged=True
            )
            investigations = repo.list_investigations(
                session, machine_id=machine.machine_id
            )
            maintenance = repo.list_maintenance_records(
                session, machine_id=machine.machine_id
            )
            imports = {imp.id: imp.source_label for imp in repo.list_data_imports(session)}

            unreviewed_cnt = sum(1 for a in anomalies if a.review_status == "unreviewed")
            confirmed_cnt = sum(1 for a in anomalies if a.review_status == "confirmed")
            open_inv_cnt = sum(
                1 for inv in investigations if inv.status in {"open", "in_review"}
            )
            latest_obj = readings[-1] if readings else None
            latest_dict = _reading_to_dict(latest_obj) if latest_obj else None
            health = classify_machine_health(
                latest_reading=latest_dict,
                sensor_config=machine.sensor_config_json,
                reading_count=len(readings),
                unreviewed_anomaly_count=unreviewed_cnt,
                confirmed_anomaly_count=confirmed_cnt,
                open_investigation_count=open_inv_cnt,
            )

            recent_slice = readings[-history_limit:] if history_limit > 0 else readings
            readings_df = pd.DataFrame(
                [
                    {
                        **_reading_to_dict(r),
                        "source_label": imports.get(r.import_id, "unknown"),
                    }
                    for r in recent_slice
                ]
            )
            quality_report = assess_data_quality(readings_df)
            latest_ts = _normalize_utc(latest_obj.timestamp) if latest_obj else None
            source_labels = (
                sorted(readings_df["source_label"].dropna().unique().tolist())
                if not readings_df.empty
                else []
            )

            return {
                "machine": _machine_to_dict(machine),
                "health": health,
                "reading_count": len(readings),
                "latest_timestamp": latest_ts,
                "freshness_status": compute_freshness_status(latest_ts),
                "latest_reading": latest_dict,
                "channel_statuses": health["channel_statuses"],
                "quality_report": quality_report,
                "readings_df": readings_df,
                "contains_synthetic_data": SYNTHETIC_SOURCE_LABEL in source_labels,
                "anomalies": [
                    {
                        "id": a.id,
                        "timestamp": _normalize_utc(a.timestamp),
                        "anomaly_score": round(float(a.anomaly_score), 4),
                        "review_status": a.review_status,
                        "detector_version": a.detector_version,
                        "reviewer_notes": a.reviewer_notes or "",
                    }
                    for a in reversed(anomalies)
                ],
                "investigations": [
                    {
                        "id": inv.id,
                        "title": inv.title,
                        "status": inv.status,
                        "incident_start": _normalize_utc(inv.incident_start),
                        "incident_end": _normalize_utc(inv.incident_end),
                        "reviewed_by": inv.reviewed_by or "",
                    }
                    for inv in investigations
                ],
                "maintenance_records": [
                    {
                        "id": m.id,
                        "event_date": _normalize_utc(m.event_date),
                        "action": m.action,
                        "downtime_minutes": m.downtime_minutes,
                        "notes": m.notes or "",
                    }
                    for m in reversed(maintenance)
                ],
            }
    except MonitoringServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise MonitoringServiceError(
            f"Failed to load health details for '{machine_id}': {exc}"
        ) from exc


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
