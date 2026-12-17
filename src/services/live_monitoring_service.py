"""Service layer for simulated live/MQTT telemetry ingestion, alert deduplication, and triage."""

from __future__ import annotations

import hashlib
import threading
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS
from src.data.live_simulator import (
    SIMULATED_LIVE_CHANNEL,
    SIMULATED_LIVE_SOURCE_LABEL,
    LiveTelemetrySimulator,
    evaluate_simulated_thresholds,
)
from src.data.synthetic_generator import default_sensor_config
from src.database import repository as repo
from src.database.connection import get_session, init_db
from src.services import investigation_service, recommendation_service
from src.services.investigation_service import InvestigationServiceError
from src.services.monitoring_service import classify_machine_health
from src.services.recommendation_service import RecommendationServiceError

_LIVE_WRITE_LOCK = threading.RLock()


class LiveMonitoringServiceError(Exception):
    """Raised when live telemetry ingestion, threshold update, or triage fails."""


def _reading_to_dict(r: Any | None) -> dict[str, Any] | None:
    """Convert SensorReading ORM row to plain dictionary for classify_machine_health."""
    if r is None:
        return None
    return {
        "temperature": r.temperature,
        "vibration": r.vibration,
        "voltage": r.voltage,
        "current": r.current,
        "rpm": r.rpm,
        "load": r.load,
    }


def _to_utc(dt: datetime | None) -> datetime | None:
    """Normalize optional datetime to timezone-aware UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _get_or_create_stream_import(
    session: Any, *, source_label: str, filename: str
) -> Any:
    """Reuse a single DataImport audit container per live stream source to avoid table bloat."""
    stream_checksum = hashlib.sha256(
        f"stream::{source_label}::{filename}".encode()
    ).hexdigest()
    existing = repo.get_data_import_by_checksum(session, stream_checksum)
    if existing is not None:
        return existing
    return repo.create_data_import(
        session,
        filename=filename,
        source_label=source_label,
        checksum=stream_checksum,
        total_rows=0,
        accepted_rows=0,
        flagged_rows=0,
        rejected_rows=0,
    )


def _compute_zscore_anomaly(
    recent_rows: list[Any],
    candidate: dict[str, Any],
) -> tuple[float, bool]:
    """Compute a lightweight robust deviation score against recent machine baseline."""
    if len(recent_rows) < 6:
        return 0.0, False
    z_values: list[float] = []
    for sensor in SENSOR_COLUMNS:
        val = candidate.get(sensor)
        if val is None:
            continue
        hist = [
            float(getattr(r, sensor))
            for r in recent_rows[-40:]
            if getattr(r, sensor) is not None
        ]
        if len(hist) < 5:
            continue
        arr = np.asarray(hist, dtype=float)
        std = float(np.std(arr, ddof=0))
        if std <= 1e-6:
            continue
        z_values.append(abs((float(val) - float(np.mean(arr))) / std))
    if not z_values:
        return 0.0, False
    max_z = max(z_values)
    # Convert z-score to negative Isolation-style score when exceeding 3.0 sigma
    score = round(0.15 - 0.08 * max_z, 4)
    return score, max_z >= 3.0


def ingest_live_reading(
    reading: dict[str, Any],
    *,
    dedup_window_minutes: int = 10,
    auto_recommendations: bool = True,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Persist one live telemetry tick safely, emit deduplicated alerts, and update recommendations."""
    machine_id = str(reading.get("machine_id") or "").strip()
    if not machine_id:
        raise LiveMonitoringServiceError("Live reading must specify 'machine_id'.")

    source_label = str(reading.get("source_label") or SIMULATED_LIVE_SOURCE_LABEL).strip()
    device_channel = str(reading.get("device_channel") or SIMULATED_LIVE_CHANNEL).strip()
    ts_utc = _to_utc(reading.get("timestamp")) or datetime.now(UTC)

    try:
        with _LIVE_WRITE_LOCK:
            init_db(database_url=database_url)
            with get_session(database_url=database_url) as session:
                machine = repo.get_machine(session, machine_id)
                if machine is None:
                    raise LiveMonitoringServiceError(
                        f"Machine '{machine_id}' is not registered."
                    )

                stream_name = (
                    "simulated_live_stream.iot"
                    if source_label == SIMULATED_LIVE_SOURCE_LABEL
                    else f"{source_label}_stream.iot"
                )
                imp = _get_or_create_stream_import(
                    session, source_label=source_label, filename=stream_name
                )

                sensor_cfg = (
                    machine.sensor_config_json
                    if isinstance(machine.sensor_config_json, dict)
                    else None
                )
                breaches = evaluate_simulated_thresholds(reading, sensor_config=sensor_cfg)
                breach_text = "; ".join(
                    f"{b['sensor']}={b['value']} ({b['bound']} {b['limit']} {b['unit']})"
                    for b in breaches
                )

                existing_keys = repo.find_existing_reading_keys(session, [machine_id])
                while (machine_id, device_channel, ts_utc) in existing_keys:
                    ts_utc = ts_utc + timedelta(milliseconds=1)

                created_rows = repo.bulk_create_sensor_readings(
                    session,
                    [
                        {
                            "machine_id": machine_id,
                            "import_id": imp.id,
                            "device_channel": device_channel,
                            "timestamp": ts_utc,
                            "temperature": reading.get("temperature"),
                            "vibration": reading.get("vibration"),
                            "voltage": reading.get("voltage"),
                            "current": reading.get("current"),
                            "rpm": reading.get("rpm"),
                            "load": reading.get("load"),
                            "failure_label": str(reading.get("failure_label") or "normal"),
                            "is_imputed": False,
                            "quality_flag": "flagged" if breaches else "ok",
                            "quality_reason": breach_text or None,
                        }
                    ],
                )
                saved_reading = created_rows[0]
                imp.total_rows += 1
                imp.accepted_rows += 1
                if breaches:
                    imp.flagged_rows += 1

                recent = repo.list_sensor_readings(session, machine_id=machine_id)
                z_score, z_flagged = _compute_zscore_anomaly(recent[:-1], reading)
                is_abnormal = bool(breaches) or z_flagged

                alert_created = False
                alert_deduplicated = False
                created_anomaly_id: int | None = None

                if is_abnormal:
                    cooldown_floor = ts_utc - timedelta(minutes=max(1, dedup_window_minutes))
                    recent_anoms = repo.list_anomalies(
                        session,
                        machine_id=machine_id,
                        start_ts=cooldown_floor,
                        review_status="unreviewed",
                        only_flagged=True,
                    )
                    breached_sensors = sorted({b["sensor"] for b in breaches})
                    duplicate_active = False
                    for prev in recent_anoms:
                        prev_notes = (prev.reviewer_notes or "").lower()
                        if not breached_sensors or any(
                            s in prev_notes for s in breached_sensors
                        ):
                            duplicate_active = True
                            break

                    if duplicate_active:
                        alert_deduplicated = True
                    else:
                        score_to_store = (
                            min(-0.08, z_score) if breaches else min(-0.02, z_score)
                        )
                        inserted_anom = repo.bulk_create_anomalies(
                            session,
                            [
                                {
                                    "machine_id": machine_id,
                                    "reading_id": saved_reading.id,
                                    "model_run_id": None,
                                    "timestamp": ts_utc,
                                    "anomaly_score": float(score_to_store),
                                    "is_anomaly": True,
                                    "threshold_used": 0.0,
                                    "detector_version": f"{source_label}-monitor-1.0",
                                    "review_status": "unreviewed",
                                    "reviewer_notes": (
                                        f"[{source_label}] Threshold exceedances: {breach_text}"
                                        if breach_text
                                        else f"[{source_label}] Multi-sensor rolling drift (>3.0 sigma)"
                                    ),
                                }
                            ],
                        )
                        alert_created = True
                        created_anomaly_id = inserted_anom[0].id

                all_unreviewed = repo.list_anomalies(
                    session,
                    machine_id=machine_id,
                    review_status="unreviewed",
                    only_flagged=True,
                )
                confirmed = repo.list_anomalies(
                    session,
                    machine_id=machine_id,
                    review_status="confirmed",
                    only_flagged=True,
                )
                health_info = classify_machine_health(
                    latest_reading=_reading_to_dict(saved_reading),
                    sensor_config=sensor_cfg,
                    reading_count=len(recent),
                    unreviewed_anomaly_count=len(all_unreviewed),
                    confirmed_anomaly_count=len(confirmed),
                )
                health_status = str(health_info["health_status"])

        recommendations: list[dict[str, Any]] = []
        if auto_recommendations and (alert_created or breaches):
            try:
                rec_res = recommendation_service.generate_recommendations_for_machine(
                    machine_id, persist=True, database_url=database_url
                )
                recommendations = rec_res["recommendations"]
            except RecommendationServiceError:
                recommendations = []

        return {
            "reading_id": saved_reading.id,
            "machine_id": machine_id,
            "timestamp": ts_utc,
            "source_label": source_label,
            "breaches": breaches,
            "health_status": health_status,
            "alert_created": alert_created,
            "alert_deduplicated": alert_deduplicated,
            "anomaly_id": created_anomaly_id,
            "recommendations": recommendations,
        }
    except LiveMonitoringServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise LiveMonitoringServiceError(f"Failed to ingest live reading: {exc}") from exc


def step_and_ingest_live_tick(
    simulator: LiveTelemetrySimulator,
    machine_id: str,
    *,
    operating_mode: str = "normal",
    fault_profile: str = "normal",
    fault_severity: float = 1.0,
    persist_to_db: bool = True,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Advance simulator one step for machine_id and optionally ingest into DB."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machine = repo.get_machine(session, machine_id)
            if machine is None:
                raise LiveMonitoringServiceError(f"Machine '{machine_id}' not found.")
            machine_type = machine.machine_type
            sensor_cfg = (
                machine.sensor_config_json
                if isinstance(machine.sensor_config_json, dict)
                else None
            )
    except LiveMonitoringServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise LiveMonitoringServiceError(f"Failed to read machine profile: {exc}") from exc

    tick = simulator.next_reading(
        machine_id,
        machine_type=machine_type,
        operating_mode=operating_mode,
        fault_profile=fault_profile,
        fault_severity=fault_severity,
        sensor_config=sensor_cfg,
    )
    if not persist_to_db:
        return {"tick": tick, "ingestion": None}

    ingestion = ingest_live_reading(tick, database_url=database_url)
    return {"tick": tick, "ingestion": ingestion}


def update_machine_thresholds(
    machine_id: str,
    threshold_updates: dict[str, dict[str, float | None]],
    *,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Update warn_low and warn_high thresholds safely on Machine.sensor_config_json."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machine = repo.get_machine(session, machine_id)
            if machine is None:
                raise LiveMonitoringServiceError(f"Machine '{machine_id}' not found.")

            cfg = (
                dict(machine.sensor_config_json)
                if isinstance(machine.sensor_config_json, dict)
                else default_sensor_config()
            )
            for sensor, bounds in threshold_updates.items():
                if sensor not in SENSOR_COLUMNS:
                    continue
                entry = dict(cfg.get(sensor) or {})
                w_low = bounds.get("warn_low")
                w_high = bounds.get("warn_high")
                if w_low is not None and w_high is not None and float(w_low) >= float(w_high):
                    raise LiveMonitoringServiceError(
                        f"'{sensor}': warn_low ({w_low}) must be strictly less than warn_high ({w_high})."
                    )
                spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
                entry.setdefault("unit", spec.unit)
                entry["warn_low"] = float(w_low) if w_low is not None else None
                entry["warn_high"] = float(w_high) if w_high is not None else None
                cfg[sensor] = entry

            updated = repo.update_machine(session, machine_id, sensor_config_json=cfg)
            return dict(updated.sensor_config_json or {})
    except LiveMonitoringServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise LiveMonitoringServiceError(f"Failed to update thresholds: {exc}") from exc


def get_live_machine_snapshot(
    machine_id: str,
    *,
    limit: int = 80,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Fetch recent telemetry rows, alerts, health status, and recommendations for Live UI."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machine = repo.get_machine(session, machine_id)
            if machine is None:
                raise LiveMonitoringServiceError(f"Machine '{machine_id}' not found.")

            readings = repo.list_sensor_readings(session, machine_id=machine_id)
            tail = readings[-limit:] if limit > 0 else readings
            unreviewed = repo.list_anomalies(
                session,
                machine_id=machine_id,
                review_status="unreviewed",
                only_flagged=True,
            )
            confirmed = repo.list_anomalies(
                session,
                machine_id=machine_id,
                review_status="confirmed",
                only_flagged=True,
            )
            sensor_cfg = (
                machine.sensor_config_json
                if isinstance(machine.sensor_config_json, dict)
                else default_sensor_config()
            )
            latest_reading = tail[-1] if tail else None
            health_info = classify_machine_health(
                latest_reading=_reading_to_dict(latest_reading),
                sensor_config=sensor_cfg,
                reading_count=len(readings),
                unreviewed_anomaly_count=len(unreviewed),
                confirmed_anomaly_count=len(confirmed),
            )
            health_status = str(health_info["health_status"])

        rows = [
            {
                "id": r.id,
                "timestamp": _to_utc(r.timestamp),
                "device_channel": r.device_channel,
                "temperature": r.temperature,
                "vibration": r.vibration,
                "voltage": r.voltage,
                "current": r.current,
                "rpm": r.rpm,
                "load": r.load,
                "quality_flag": r.quality_flag,
                "quality_reason": r.quality_reason or "",
            }
            for r in tail
        ]
        df = pd.DataFrame(rows)
        alerts = [
            {
                "id": a.id,
                "timestamp": _to_utc(a.timestamp).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "anomaly_score": round(float(a.anomaly_score), 4),
                "detector_version": a.detector_version,
                "review_status": a.review_status,
                "notes": a.reviewer_notes or "",
            }
            for a in reversed(unreviewed[-15:])
        ]
        recs = recommendation_service.list_recommendations(
            machine_id=machine_id, database_url=database_url
        )

        return {
            "machine_id": machine_id,
            "machine_name": machine.name,
            "machine_type": machine.machine_type,
            "health_status": health_status,
            "sensor_config": sensor_cfg,
            "readings_df": df,
            "alerts": alerts,
            "recommendations": recs,
        }
    except LiveMonitoringServiceError:
        raise
    except (RecommendationServiceError, SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise LiveMonitoringServiceError(f"Failed to load live snapshot: {exc}") from exc


def open_investigation_from_live_alert(
    machine_id: str,
    *,
    alert_summary: str,
    window_minutes: int = 60,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Open an investigation case from a live alert, extract evidence, and link recommendations."""
    now_utc = datetime.now(UTC)
    start_utc = now_utc - timedelta(minutes=max(5, window_minutes))
    try:
        snap = get_live_machine_snapshot(machine_id, limit=60, database_url=database_url)
        df = snap["readings_df"]
        if not df.empty:
            start_utc = _to_utc(df["timestamp"].min().to_pydatetime()) or start_utc
            end_utc = _to_utc(df["timestamp"].max().to_pydatetime()) or now_utc
        else:
            end_utc = now_utc

        case = investigation_service.create_case(
            machine_id=machine_id,
            title=f"Live IoT Alert Triage — {machine_id} ({end_utc.strftime('%Y-%m-%d %H:%M UTC')})",
            incident_start=start_utc,
            incident_end=end_utc,
            status="open",
            observed_symptoms=alert_summary.strip() or f"Live monitoring alert triggered on {machine_id}.",
            notes="Initiated directly from Phase 3 Live Monitoring telemetry alert.",
            database_url=database_url,
        )
        ext = investigation_service.auto_extract_window_evidence(
            case["id"], database_url=database_url
        )
        investigation_service.attach_evidence(
            case["id"],
            evidence_type="manual_note",
            stance="supporting",
            description=f"[Simulated Live IoT Alert] {alert_summary.strip()}",
            created_by="live_monitor",
            database_url=database_url,
        )
        recommendation_service.generate_recommendations_for_machine(
            machine_id,
            investigation_id=case["id"],
            persist=True,
            database_url=database_url,
        )
        return {
            "case": case,
            "evidence_extracted": ext.get("evidence_added", 0),
        }
    except (InvestigationServiceError, RecommendationServiceError) as exc:
        raise LiveMonitoringServiceError(f"Failed to escalate live alert to case: {exc}") from exc
