"""Investigation case management and forensic workflow service."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from src.database import repository as repo
from src.database.connection import get_session, init_db
from src.database.models import Anomaly, SensorReading
from src.forensics.event_reconstruction import (
    TIMELINE_STAGES,
    decode_manual_event,
    encode_manual_event,
    reconstruct_event_timeline,
)
from src.forensics.evidence import (
    VALID_EVIDENCE_STANCES,
    VALID_EVIDENCE_TYPES,
    build_manual_evidence_payload,
    extract_anomaly_evidence,
    extract_threshold_evidence,
)
from src.forensics.explainability import (
    MODEL_LIMITATIONS_NOTE,
    compute_case_baseline_deltas,
    compute_classifier_explainability,
    flatten_rule_evidence_traceability,
)
from src.forensics.relationships import (
    DEFAULT_MIN_SAMPLES,
    VALID_CORRELATION_METHODS,
    compute_sensor_relationships,
)
from src.forensics.root_cause import score_root_cause_hypotheses
from src.forensics.what_if import HYPOTHETICAL_LABEL, run_what_if_simulation
from src.ml.model_registry import load_model_artifact
from src.utils.freshness import assess_data_quality

VALID_CASE_STATUSES = ("open", "in_review", "closed")


class InvestigationServiceError(Exception):
    """Raised when investigation case validation or persistence fails."""


def _to_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _serialize_case(inv: Any) -> dict[str, Any]:
    """Convert an Investigation ORM row to a UI-friendly dictionary."""
    return {
        "id": inv.id,
        "machine_id": inv.machine_id,
        "title": inv.title,
        "incident_start": _to_utc(inv.incident_start),
        "incident_end": _to_utc(inv.incident_end),
        "status": inv.status,
        "observed_symptoms": inv.observed_symptoms or "",
        "notes": inv.notes or "",
        "created_at": _to_utc(inv.created_at),
        "updated_at": _to_utc(inv.updated_at),
        "reviewed_by": inv.reviewed_by or "",
        "reviewed_at": _to_utc(inv.reviewed_at) if inv.reviewed_at else None,
    }


def create_case(
    *,
    machine_id: str,
    title: str,
    incident_start: datetime,
    incident_end: datetime,
    status: str = "open",
    observed_symptoms: str | None = None,
    notes: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Create a new failure investigation case with window validation."""
    if not title or not title.strip():
        raise InvestigationServiceError("Case title cannot be empty.")
    if status not in VALID_CASE_STATUSES:
        raise InvestigationServiceError(
            f"Invalid status '{status}'. Must be one of: {', '.join(VALID_CASE_STATUSES)}."
        )
    start_utc = _to_utc(incident_start)
    end_utc = _to_utc(incident_end)
    if end_utc < start_utc:
        raise InvestigationServiceError(
            "incident_end must be on or after incident_start."
        )

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            if repo.get_machine(session, machine_id) is None:
                raise InvestigationServiceError(
                    f"Machine '{machine_id}' is not registered."
                )
            inv = repo.create_investigation(
                session,
                machine_id=machine_id,
                title=title.strip(),
                incident_start=start_utc,
                incident_end=end_utc,
                status=status,
                observed_symptoms=observed_symptoms,
                notes=notes,
            )
            return _serialize_case(inv)
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(f"Failed to create case: {exc}") from exc


def list_cases(
    *,
    machine_id: str | None = None,
    status: str | None = None,
    search_query: str | None = None,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """List investigation cases filtered optionally by machine, status, and search query."""
    if status is not None and status not in VALID_CASE_STATUSES:
        raise InvestigationServiceError(
            f"Invalid filter status '{status}'."
        )
    query_norm = search_query.strip().lower() if search_query and search_query.strip() else None
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            rows = repo.list_investigations(
                session, machine_id=machine_id, status=status
            )
            serialized = [_serialize_case(r) for r in rows]
            if query_norm is None:
                return serialized
            filtered: list[dict[str, Any]] = []
            for case in serialized:
                haystack = " ".join(
                    [
                        str(case["id"]),
                        f"#{case['id']}",
                        case["machine_id"],
                        case["title"],
                        case["status"],
                        case["observed_symptoms"],
                        case["notes"],
                        case["reviewed_by"],
                    ]
                ).lower()
                if query_norm in haystack:
                    filtered.append(case)
            return filtered
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(f"Failed to list cases: {exc}") from exc


def get_case(
    investigation_id: int,
    *,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Retrieve a single investigation case by ID."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            inv = repo.get_investigation(session, investigation_id)
            if inv is None:
                raise InvestigationServiceError(
                    f"Investigation case #{investigation_id} not found."
                )
            return _serialize_case(inv)
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(f"Failed to fetch case: {exc}") from exc


def update_case(
    investigation_id: int,
    *,
    title: str | None = None,
    incident_start: datetime | None = None,
    incident_end: datetime | None = None,
    status: str | None = None,
    observed_symptoms: str | None = None,
    notes: str | None = None,
    reviewed_by: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Update an investigation case and record reviewer audit timestamps."""
    if status is not None and status not in VALID_CASE_STATUSES:
        raise InvestigationServiceError(
            f"Invalid status '{status}'. Must be one of: {', '.join(VALID_CASE_STATUSES)}."
        )
    if title is not None and not title.strip():
        raise InvestigationServiceError("Case title cannot be empty.")

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            existing = repo.get_investigation(session, investigation_id)
            if existing is None:
                raise InvestigationServiceError(
                    f"Investigation case #{investigation_id} not found."
                )

            new_start = (
                _to_utc(incident_start)
                if incident_start is not None
                else _to_utc(existing.incident_start)
            )
            new_end = (
                _to_utc(incident_end)
                if incident_end is not None
                else _to_utc(existing.incident_end)
            )
            if new_end < new_start:
                raise InvestigationServiceError(
                    "incident_end must be on or after incident_start."
                )

            updates: dict[str, Any] = {
                "incident_start": new_start,
                "incident_end": new_end,
            }
            if title is not None:
                updates["title"] = title.strip()
            if status is not None:
                updates["status"] = status
            if observed_symptoms is not None:
                updates["observed_symptoms"] = observed_symptoms
            if notes is not None:
                updates["notes"] = notes
            if reviewed_by is not None and reviewed_by.strip():
                updates["reviewed_by"] = reviewed_by.strip()
                updates["reviewed_at"] = datetime.now(UTC)
            elif status in {"in_review", "closed"} and existing.reviewed_at is None:
                updates["reviewed_at"] = datetime.now(UTC)

            updated = repo.update_investigation(session, investigation_id, **updates)
            return _serialize_case(updated)
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(
            f"Failed to update case #{investigation_id}: {exc}"
        ) from exc


def delete_case(
    investigation_id: int,
    *,
    database_url: str | None = None,
) -> None:
    """Delete an investigation case and its cascaded evidence/reports."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            repo.delete_investigation(session, investigation_id)
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(
            f"Failed to delete case #{investigation_id}: {exc}"
        ) from exc


def attach_evidence(
    investigation_id: int,
    *,
    evidence_type: str,
    description: str,
    stance: str = "supporting",
    reading_id: int | None = None,
    anomaly_id: int | None = None,
    created_by: str = "investigator",
    database_url: str | None = None,
) -> dict[str, Any]:
    """Validate and persist a structured evidence item linked to a case."""
    try:
        payload = build_manual_evidence_payload(
            description,
            evidence_type=evidence_type,
            stance=stance,
            created_by=created_by,
            reading_id=reading_id,
            anomaly_id=anomaly_id,
        )
    except ValueError as exc:
        raise InvestigationServiceError(str(exc)) from exc

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            if repo.get_investigation(session, investigation_id) is None:
                raise InvestigationServiceError(
                    f"Investigation case #{investigation_id} not found."
                )
            item = repo.add_investigation_evidence(
                session,
                investigation_id=investigation_id,
                **payload,
            )
            return {
                "id": item.id,
                "investigation_id": item.investigation_id,
                "evidence_type": item.evidence_type,
                "stance": item.stance,
                "reading_id": item.reading_id,
                "anomaly_id": item.anomaly_id,
                "description": item.description,
                "created_by": item.created_by,
                "created_at": _to_utc(item.created_at),
            }
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(f"Failed to attach evidence: {exc}") from exc


def list_case_evidence(
    investigation_id: int,
    *,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Return attached evidence items with linked source timestamps."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            if repo.get_investigation(session, investigation_id) is None:
                raise InvestigationServiceError(
                    f"Investigation case #{investigation_id} not found."
                )
            rows = repo.list_investigation_evidence(session, investigation_id)
            results: list[dict[str, Any]] = []
            for item in rows:
                source_ts = None
                if item.reading_id is not None:
                    reading = session.get(SensorReading, item.reading_id)
                    if reading is not None:
                        source_ts = _to_utc(reading.timestamp)
                elif item.anomaly_id is not None:
                    anom = session.get(Anomaly, item.anomaly_id)
                    if anom is not None:
                        source_ts = _to_utc(anom.timestamp)
                results.append(
                    {
                        "id": item.id,
                        "investigation_id": item.investigation_id,
                        "evidence_type": item.evidence_type,
                        "stance": item.stance,
                        "reading_id": item.reading_id,
                        "anomaly_id": item.anomaly_id,
                        "source_timestamp": (
                            source_ts.strftime("%Y-%m-%d %H:%M:%S UTC")
                            if source_ts
                            else "-"
                        ),
                        "description": item.description,
                        "created_by": item.created_by,
                        "created_at": _to_utc(item.created_at),
                    }
                )
            return results
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(f"Failed to list case evidence: {exc}") from exc


def get_case_window_candidates(
    investigation_id: int,
    *,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Return readings and anomalies inside the case's incident window."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            inv = repo.get_investigation(session, investigation_id)
            if inv is None:
                raise InvestigationServiceError(
                    f"Investigation case #{investigation_id} not found."
                )
            readings = repo.list_sensor_readings(
                session,
                machine_id=inv.machine_id,
                start_ts=_to_utc(inv.incident_start),
                end_ts=_to_utc(inv.incident_end),
            )
            anomalies = repo.list_anomalies(
                session,
                machine_id=inv.machine_id,
                start_ts=_to_utc(inv.incident_start),
                end_ts=_to_utc(inv.incident_end),
                only_flagged=True,
            )
            return {
                "readings": [
                    {
                        "id": r.id,
                        "timestamp": _to_utc(r.timestamp).strftime("%Y-%m-%d %H:%M UTC"),
                        "temperature": r.temperature,
                        "vibration": r.vibration,
                        "voltage": r.voltage,
                    }
                    for r in readings
                ],
                "anomalies": [
                    {
                        "id": a.id,
                        "reading_id": a.reading_id,
                        "timestamp": _to_utc(a.timestamp).strftime("%Y-%m-%d %H:%M UTC"),
                        "anomaly_score": round(a.anomaly_score, 4),
                        "detector_version": a.detector_version,
                        "review_status": a.review_status,
                    }
                    for a in anomalies
                ],
            }
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(
            f"Failed to load case window candidates: {exc}"
        ) from exc


def auto_extract_window_evidence(
    investigation_id: int,
    *,
    created_by: str = "forensics_extractor",
    database_url: str | None = None,
) -> dict[str, Any]:
    """Extract and persist window anomalies and threshold exceedances without duplicating."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            inv = repo.get_investigation(session, investigation_id)
            if inv is None:
                raise InvestigationServiceError(
                    f"Investigation case #{investigation_id} not found."
                )
            machine = repo.get_machine(session, inv.machine_id)
            sensor_cfg = (
                machine.sensor_config_json
                if machine and isinstance(machine.sensor_config_json, dict)
                else None
            )
            readings = repo.list_sensor_readings(
                session,
                machine_id=inv.machine_id,
                start_ts=_to_utc(inv.incident_start),
                end_ts=_to_utc(inv.incident_end),
            )
            anomalies = repo.list_anomalies(
                session,
                machine_id=inv.machine_id,
                start_ts=_to_utc(inv.incident_start),
                end_ts=_to_utc(inv.incident_end),
                only_flagged=True,
            )
            existing = repo.list_investigation_evidence(session, investigation_id)
            existing_sigs = {
                (e.evidence_type, e.reading_id, e.anomaly_id, e.description)
                for e in existing
            }

            readings_df = pd.DataFrame(
                [
                    {
                        "reading_id": r.id,
                        "timestamp": _to_utc(r.timestamp),
                        "temperature": r.temperature,
                        "vibration": r.vibration,
                        "voltage": r.voltage,
                        "current": r.current,
                        "rpm": r.rpm,
                        "load": r.load,
                    }
                    for r in readings
                ]
            )
            anom_dicts = [
                {
                    "id": a.id,
                    "reading_id": a.reading_id,
                    "timestamp": _to_utc(a.timestamp),
                    "anomaly_score": a.anomaly_score,
                    "detector_version": a.detector_version,
                    "review_status": a.review_status,
                }
                for a in anomalies
            ]

            candidates = extract_anomaly_evidence(anom_dicts) + extract_threshold_evidence(
                readings_df, sensor_config=sensor_cfg
            )
            added = 0
            for cand in candidates:
                sig = (
                    cand["evidence_type"],
                    cand.get("reading_id"),
                    cand.get("anomaly_id"),
                    cand["description"],
                )
                if sig in existing_sigs:
                    continue
                repo.add_investigation_evidence(
                    session,
                    investigation_id=investigation_id,
                    evidence_type=cand["evidence_type"],
                    description=cand["description"],
                    stance=cand["stance"],
                    reading_id=cand.get("reading_id"),
                    anomaly_id=cand.get("anomaly_id"),
                    created_by=created_by,
                )
                existing_sigs.add(sig)
                added += 1

            return {
                "investigation_id": investigation_id,
                "candidates_found": len(candidates),
                "evidence_added": added,
            }
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(
            f"Failed to extract window evidence: {exc}"
        ) from exc


def remove_evidence(
    evidence_id: int,
    *,
    database_url: str | None = None,
) -> None:
    """Delete an attached evidence record by ID."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            repo.delete_investigation_evidence(session, evidence_id)
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(
            f"Failed to delete evidence #{evidence_id}: {exc}"
        ) from exc


def get_case_timeline(
    investigation_id: int,
    *,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Reconstruct chronological incident timeline with gaps and manual edits."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            inv = repo.get_investigation(session, investigation_id)
            if inv is None:
                raise InvestigationServiceError(
                    f"Investigation case #{investigation_id} not found."
                )
            machine = repo.get_machine(session, inv.machine_id)
            sensor_cfg = (
                machine.sensor_config_json
                if machine and isinstance(machine.sensor_config_json, dict)
                else None
            )
            start_utc = _to_utc(inv.incident_start)
            end_utc = _to_utc(inv.incident_end)
            readings = repo.list_sensor_readings(
                session,
                machine_id=inv.machine_id,
                start_ts=start_utc,
                end_ts=end_utc,
            )
            anomalies = repo.list_anomalies(
                session,
                machine_id=inv.machine_id,
                start_ts=start_utc,
                end_ts=end_utc,
                only_flagged=True,
            )
            maint = repo.list_maintenance_records(
                session,
                machine_id=inv.machine_id,
                start_ts=start_utc,
                end_ts=end_utc + pd.Timedelta(hours=12),
            )
            ev_rows = repo.list_investigation_evidence(session, investigation_id)

            readings_df = pd.DataFrame(
                [
                    {
                        "reading_id": r.id,
                        "timestamp": _to_utc(r.timestamp),
                        "temperature": r.temperature,
                        "vibration": r.vibration,
                        "voltage": r.voltage,
                        "current": r.current,
                        "rpm": r.rpm,
                        "load": r.load,
                    }
                    for r in readings
                ]
            )
            anom_dicts = [
                {
                    "id": a.id,
                    "timestamp": _to_utc(a.timestamp),
                    "anomaly_score": a.anomaly_score,
                    "detector_version": a.detector_version,
                    "review_status": a.review_status,
                }
                for a in anomalies
            ]
            maint_dicts = [
                {
                    "id": m.id,
                    "event_date": _to_utc(m.event_date),
                    "action": m.action,
                    "notes": m.notes,
                    "downtime_minutes": m.downtime_minutes,
                }
                for m in maint
            ]
            manual_dicts = [
                {
                    "id": e.id,
                    "description": e.description,
                    "created_by": e.created_by,
                    "created_at": _to_utc(e.created_at),
                }
                for e in ev_rows
                if e.evidence_type == "timeline_event"
            ]
            dq = assess_data_quality(readings_df)
            timeline = reconstruct_event_timeline(
                readings_df,
                sensor_config=sensor_cfg,
                anomalies=anom_dicts,
                maintenance_records=maint_dicts,
                manual_events=manual_dicts,
                data_quality=dq,
                incident_start=start_utc,
                incident_end=end_utc,
            )
            timeline["case"] = _serialize_case(inv)
            timeline["manual_events"] = manual_dicts
            return timeline
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(
            f"Failed to build timeline for case #{investigation_id}: {exc}"
        ) from exc


def add_or_update_timeline_event(
    investigation_id: int,
    *,
    event_time: datetime,
    stage: str,
    description: str,
    edited_by: str,
    existing_evidence_id: int | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Add or edit a manual investigator timeline event preserving audit trail."""
    if stage not in TIMELINE_STAGES:
        raise InvestigationServiceError(f"Unsupported timeline stage: '{stage}'.")
    if not description or not description.strip():
        raise InvestigationServiceError("Timeline event description cannot be empty.")
    if not edited_by or not edited_by.strip():
        raise InvestigationServiceError("Auditor name (edited_by) is required.")

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            if repo.get_investigation(session, investigation_id) is None:
                raise InvestigationServiceError(
                    f"Investigation case #{investigation_id} not found."
                )

            if existing_evidence_id is None:
                encoded = encode_manual_event(
                    event_time=event_time,
                    stage=stage,
                    description=description,
                    edited_by=edited_by,
                )
                item = repo.add_investigation_evidence(
                    session,
                    investigation_id=investigation_id,
                    evidence_type="timeline_event",
                    stance="context",
                    description=encoded,
                    created_by=edited_by.strip(),
                )
            else:
                existing_rows = repo.list_investigation_evidence(
                    session, investigation_id
                )
                target = next(
                    (e for e in existing_rows if e.id == existing_evidence_id), None
                )
                if target is None:
                    raise InvestigationServiceError(
                        f"Timeline event #{existing_evidence_id} not found on case #{investigation_id}."
                    )
                prev = decode_manual_event(target.description, target.created_at)
                encoded = encode_manual_event(
                    event_time=event_time,
                    stage=stage,
                    description=description,
                    edited_by=edited_by,
                    audit_log=prev.get("audit_log", []),
                )
                item = repo.update_investigation_evidence(
                    session,
                    existing_evidence_id,
                    description=encoded,
                    created_by=edited_by.strip(),
                )
            decoded = decode_manual_event(item.description, item.created_at)
            return {
                "id": item.id,
                "investigation_id": item.investigation_id,
                "event_time": decoded["event_time"],
                "stage": decoded["stage"],
                "description": decoded["description"],
                "created_by": item.created_by,
                "audit_log": decoded["audit_log"],
            }
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(
            f"Failed to save timeline event: {exc}"
        ) from exc


def generate_case_hypotheses(
    investigation_id: int,
    *,
    classifier_predictions: list[dict[str, Any]] | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Evaluate deterministic root-cause hypotheses for an investigation window."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            inv = repo.get_investigation(session, investigation_id)
            if inv is None:
                raise InvestigationServiceError(
                    f"Investigation case #{investigation_id} not found."
                )
            machine = repo.get_machine(session, inv.machine_id)
            sensor_cfg = (
                machine.sensor_config_json
                if machine and isinstance(machine.sensor_config_json, dict)
                else None
            )
            readings = repo.list_sensor_readings(
                session,
                machine_id=inv.machine_id,
                start_ts=_to_utc(inv.incident_start),
                end_ts=_to_utc(inv.incident_end),
            )
            anomalies = repo.list_anomalies(
                session,
                machine_id=inv.machine_id,
                start_ts=_to_utc(inv.incident_start),
                end_ts=_to_utc(inv.incident_end),
                only_flagged=True,
            )
            ev_rows = repo.list_investigation_evidence(session, investigation_id)

            readings_df = pd.DataFrame(
                [
                    {
                        "reading_id": r.id,
                        "machine_id": r.machine_id,
                        "timestamp": _to_utc(r.timestamp),
                        "temperature": r.temperature,
                        "vibration": r.vibration,
                        "voltage": r.voltage,
                        "current": r.current,
                        "rpm": r.rpm,
                        "load": r.load,
                        "quality_flag": r.quality_flag,
                    }
                    for r in readings
                ]
            )
            anom_dicts = [
                {
                    "id": a.id,
                    "reading_id": a.reading_id,
                    "timestamp": _to_utc(a.timestamp),
                    "anomaly_score": a.anomaly_score,
                    "review_status": a.review_status,
                }
                for a in anomalies
            ]
            ev_dicts = [
                {
                    "id": e.id,
                    "evidence_type": e.evidence_type,
                    "stance": e.stance,
                    "description": e.description,
                }
                for e in ev_rows
            ]
            dq = assess_data_quality(readings_df)
            scored = score_root_cause_hypotheses(
                readings_df,
                sensor_config=sensor_cfg,
                anomalies=anom_dicts,
                attached_evidence=ev_dicts,
                data_quality=dq,
                classifier_predictions=classifier_predictions,
            )
            return {
                "case": _serialize_case(inv),
                "data_quality": dq,
                "hypotheses": scored["hypotheses"],
                "disclaimer": scored["disclaimer"],
            }
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(
            f"Failed to score root-cause hypotheses: {exc}"
        ) from exc


def analyze_case_relationships(
    investigation_id: int,
    *,
    sensor_a: str = "vibration",
    sensor_b: str = "temperature",
    method: str = "pearson",
    max_lag: int = 6,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Compute exploratory sensor correlation and lag metrics for an investigation window."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            inv = repo.get_investigation(session, investigation_id)
            if inv is None:
                raise InvestigationServiceError(
                    f"Investigation case #{investigation_id} not found."
                )
            readings = repo.list_sensor_readings(
                session,
                machine_id=inv.machine_id,
                start_ts=_to_utc(inv.incident_start),
                end_ts=_to_utc(inv.incident_end),
            )
            readings_df = pd.DataFrame(
                [
                    {
                        "timestamp": _to_utc(r.timestamp),
                        "temperature": r.temperature,
                        "vibration": r.vibration,
                        "voltage": r.voltage,
                        "current": r.current,
                        "rpm": r.rpm,
                        "load": r.load,
                    }
                    for r in readings
                ]
            )
            result = compute_sensor_relationships(
                readings_df,
                sensor_a=sensor_a,
                sensor_b=sensor_b,
                method=method,
                max_lag=max_lag,
                min_samples=min_samples,
            )
            result["case"] = _serialize_case(inv)
            return result
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(
            f"Failed to analyze sensor relationships: {exc}"
        ) from exc


def _load_latest_model_bundle(
    session: Any, *, machine_id: str, model_name: str
) -> dict[str, Any] | None:
    """Safely load latest persisted model artifact on disk if available."""
    runs = repo.list_model_runs(session, machine_id=machine_id, model_name=model_name)
    if not runs and model_name == "random_forest":
        runs = repo.list_model_runs(session, model_name=model_name)
    for run in runs:
        if not run.artifact_path:
            continue
        p = Path(run.artifact_path)
        if p.is_file():
            try:
                loaded = load_model_artifact(p)
                if isinstance(loaded, dict):
                    return loaded
            except (OSError, ValueError):
                continue
    return None


def simulate_what_if_scenario(
    machine_id: str,
    *,
    adjustments: dict[str, dict[str, float]] | None = None,
    investigation_id: int | None = None,
    start_ts: datetime | None = None,
    end_ts: datetime | None = None,
    include_models: bool = True,
    window: int = 6,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Run non-destructive what-if comparison on stored telemetry (read-only DB access)."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machine = repo.get_machine(session, machine_id)
            if machine is None:
                raise InvestigationServiceError(f"Machine '{machine_id}' not found.")
            sensor_cfg = (
                machine.sensor_config_json
                if isinstance(machine.sensor_config_json, dict)
                else None
            )
            win_start = _to_utc(start_ts) if start_ts is not None else None
            win_end = _to_utc(end_ts) if end_ts is not None else None
            if investigation_id is not None:
                inv = repo.get_investigation(session, investigation_id)
                if inv is None:
                    raise InvestigationServiceError(
                        f"Investigation case #{investigation_id} not found."
                    )
                win_start = _to_utc(inv.incident_start)
                win_end = _to_utc(inv.incident_end)

            readings = repo.list_sensor_readings(
                session,
                machine_id=machine_id,
                start_ts=win_start,
                end_ts=win_end,
            )
            if not readings:
                raise InvestigationServiceError(
                    f"No sensor readings available for '{machine_id}' in the selected window."
                )

            readings_df = pd.DataFrame(
                [
                    {
                        "reading_id": r.id,
                        "machine_id": r.machine_id,
                        "timestamp": _to_utc(r.timestamp),
                        "temperature": r.temperature,
                        "vibration": r.vibration,
                        "voltage": r.voltage,
                        "current": r.current,
                        "rpm": r.rpm,
                        "load": r.load,
                    }
                    for r in readings
                ]
            )

            anom_artifact = (
                _load_latest_model_bundle(
                    session, machine_id=machine_id, model_name="isolation_forest"
                )
                if include_models
                else None
            )
            clf_artifact = (
                _load_latest_model_bundle(
                    session, machine_id=machine_id, model_name="random_forest"
                )
                if include_models
                else None
            )

            return run_what_if_simulation(
                readings_df,
                adjustments=adjustments,
                sensor_config=sensor_cfg,
                anomaly_artifact=anom_artifact,
                classifier_artifact=clf_artifact,
                window=window,
            )
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(
            f"What-if simulation failed: {exc}"
        ) from exc


def get_explainability_report(
    *,
    investigation_id: int | None = None,
    machine_id: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Build combined ML importance, baseline delta, and rule-evidence explainability payload."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            case_payload: dict[str, Any] | None = None
            target_machine_id = machine_id
            start_ts: datetime | None = None
            end_ts: datetime | None = None

            if investigation_id is not None:
                inv = repo.get_investigation(session, investigation_id)
                if inv is None:
                    raise InvestigationServiceError(
                        f"Investigation case #{investigation_id} not found."
                    )
                case_payload = _serialize_case(inv)
                target_machine_id = inv.machine_id
                start_ts = _to_utc(inv.incident_start)
                end_ts = _to_utc(inv.incident_end)

            if target_machine_id is None:
                machines = repo.list_machines(session, enabled_only=False)
                if not machines:
                    raise InvestigationServiceError(
                        "No registered machines available for explainability."
                    )
                target_machine_id = machines[0].machine_id

            machine = repo.get_machine(session, target_machine_id)
            sensor_cfg = (
                machine.sensor_config_json
                if machine and isinstance(machine.sensor_config_json, dict)
                else None
            )

            all_readings = repo.list_sensor_readings(session, machine_id=target_machine_id)
            all_df = pd.DataFrame(
                [
                    {
                        "reading_id": r.id,
                        "machine_id": r.machine_id,
                        "timestamp": _to_utc(r.timestamp),
                        "temperature": r.temperature,
                        "vibration": r.vibration,
                        "voltage": r.voltage,
                        "current": r.current,
                        "rpm": r.rpm,
                        "load": r.load,
                        "failure_label": r.failure_label,
                    }
                    for r in all_readings
                ]
            )

            if start_ts is not None and end_ts is not None and not all_df.empty:
                case_df = all_df[
                    (all_df["timestamp"] >= start_ts) & (all_df["timestamp"] <= end_ts)
                ].copy()
                baseline_df = all_df[all_df["timestamp"] < start_ts].copy()
            else:
                case_df = all_df.copy()
                baseline_df = pd.DataFrame()

            # Load all labelled readings if classifier was trained fleet-wide
            eval_df = case_df
            clf_bundle = _load_latest_model_bundle(
                session, machine_id=target_machine_id, model_name="random_forest"
            )
            if clf_bundle is not None:
                fleet_readings = repo.list_sensor_readings(session)
                fleet_df = pd.DataFrame(
                    [
                        {
                            "machine_id": r.machine_id,
                            "timestamp": _to_utc(r.timestamp),
                            "temperature": r.temperature,
                            "vibration": r.vibration,
                            "voltage": r.voltage,
                            "current": r.current,
                            "rpm": r.rpm,
                            "load": r.load,
                            "failure_label": r.failure_label,
                        }
                        for r in fleet_readings
                        if r.failure_label is not None and r.failure_label.strip() != ""
                    ]
                )
                if not fleet_df.empty:
                    eval_df = fleet_df

            anomalies = (
                repo.list_anomalies(
                    session,
                    machine_id=target_machine_id,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    only_flagged=True,
                )
                if start_ts is not None and end_ts is not None
                else repo.list_anomalies(session, machine_id=target_machine_id, only_flagged=True)
            )
            ev_rows = (
                repo.list_investigation_evidence(session, investigation_id)
                if investigation_id is not None
                else []
            )

        clf_explain = compute_classifier_explainability(clf_bundle, eval_df)
        baseline_deltas = compute_case_baseline_deltas(
            case_df, baseline_df=baseline_df, sensor_config=sensor_cfg
        )

        if investigation_id is not None:
            scored = generate_case_hypotheses(investigation_id, database_url=database_url)
        else:
            scored = score_root_cause_hypotheses(
                case_df,
                sensor_config=sensor_cfg,
                anomalies=[
                    {
                        "id": a.id,
                        "reading_id": a.reading_id,
                        "timestamp": _to_utc(a.timestamp),
                        "anomaly_score": a.anomaly_score,
                        "review_status": a.review_status,
                    }
                    for a in anomalies
                ],
                data_quality=assess_data_quality(case_df),
            )

        rule_trace = flatten_rule_evidence_traceability(scored)
        attached_evidence = [
            {
                "evidence_id": e.id,
                "evidence_type": e.evidence_type,
                "stance": e.stance,
                "reading_id": e.reading_id,
                "anomaly_id": e.anomaly_id,
                "description": e.description,
            }
            for e in ev_rows
        ]
        return {
            "machine_id": target_machine_id,
            "case": case_payload,
            "limitations_note": MODEL_LIMITATIONS_NOTE,
            "classifier_explainability": clf_explain,
            "baseline_deltas": baseline_deltas,
            "rule_traceability": rule_trace,
            "attached_evidence": attached_evidence,
            "hypotheses": scored["hypotheses"],
        }
    except InvestigationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise InvestigationServiceError(
            f"Failed to build explainability report: {exc}"
        ) from exc


__all__ = [
    "HYPOTHETICAL_LABEL",
    "MODEL_LIMITATIONS_NOTE",
    "TIMELINE_STAGES",
    "VALID_CASE_STATUSES",
    "VALID_CORRELATION_METHODS",
    "VALID_EVIDENCE_STANCES",
    "VALID_EVIDENCE_TYPES",
    "InvestigationServiceError",
    "add_or_update_timeline_event",
    "analyze_case_relationships",
    "attach_evidence",
    "auto_extract_window_evidence",
    "create_case",
    "delete_case",
    "generate_case_hypotheses",
    "get_case",
    "get_case_timeline",
    "get_case_window_candidates",
    "get_explainability_report",
    "list_case_evidence",
    "list_cases",
    "remove_evidence",
    "simulate_what_if_scenario",
    "update_case",
]
