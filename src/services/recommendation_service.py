"""Service layer for evidence-based corrective action recommendations."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from src.database import repository as repo
from src.database.connection import get_session, init_db
from src.database.models import utc_now
from src.forensics.recommendations import (
    EVIDENCE_DISCLAIMER,
    VALID_CONFIRMATION_STATUSES,
    VALID_PRIORITY_LEVELS,
    generate_recommendations_from_telemetry,
)
from src.services.anomaly_service import AnomalyServiceError, list_filtered_anomalies
from src.utils.freshness import assess_data_quality


class RecommendationServiceError(Exception):
    """Raised when recommendation generation or confirmation persistence fails."""


def _to_utc(dt: datetime | None) -> datetime | None:
    """Normalize optional datetime to timezone-aware UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _serialize_recommendation(rec: Any) -> dict[str, Any]:
    """Convert MaintenanceRecommendation ORM object into structured dict."""
    created_utc = _to_utc(rec.created_at)
    updated_utc = _to_utc(rec.updated_at)
    confirmed_utc = _to_utc(rec.confirmed_at)
    return {
        "id": rec.id,
        "machine_id": rec.machine_id,
        "investigation_id": rec.investigation_id,
        "anomaly_id": rec.anomaly_id,
        "rule_code": rec.rule_code,
        "detected_symptom": rec.detected_symptom,
        "priority": rec.priority,
        "evidence_strength": rec.evidence_strength,
        "evidence_score": round(float(rec.evidence_score or 0.0), 1),
        "possible_causes": list(rec.possible_causes_json or []),
        "recommended_inspection_steps": list(rec.inspection_steps_json or []),
        "suggested_action": rec.suggested_action,
        "supporting_evidence": list(rec.supporting_evidence_json or []),
        "safety_notice": rec.safety_notice,
        "confirmation_status": rec.confirmation_status,
        "technician_name": rec.technician_name or "",
        "technician_notes": rec.technician_notes or "",
        "confirmed_at": confirmed_utc,
        "created_at": created_utc,
        "created_at_str": (
            created_utc.strftime("%Y-%m-%d %H:%M UTC") if created_utc else "-"
        ),
        "updated_at": updated_utc,
        "evidence_disclaimer": EVIDENCE_DISCLAIMER,
    }


def generate_recommendations_for_machine(
    machine_id: str,
    *,
    investigation_id: int | None = None,
    persist: bool = True,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Evaluate machine telemetry, anomalies, and evidence to generate recommendations."""
    clean_id = machine_id.strip() if machine_id else ""
    if not clean_id:
        raise RecommendationServiceError("machine_id is required.")

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machine = repo.get_machine(session, clean_id)
            if machine is None:
                raise RecommendationServiceError(f"Machine '{clean_id}' not found.")

            readings = repo.list_sensor_readings(session, machine_id=clean_id)
            sensor_config = (
                machine.sensor_config_json
                if isinstance(machine.sensor_config_json, dict)
                else None
            )
            if investigation_id is not None:
                ev_rows = repo.list_investigation_evidence(session, investigation_id)
                attached_evidence = [
                    {
                        "id": ev.id,
                        "stance": ev.stance,
                        "description": ev.description,
                        "evidence_type": ev.evidence_type,
                    }
                    for ev in ev_rows
                ]
            else:
                # Include supporting evidence from recent open/in-review cases on this machine
                cases = repo.list_investigations(session, machine_id=clean_id)
                attached_evidence = []
                for case in cases[:3]:
                    if case.status in {"open", "in_review"}:
                        for ev in repo.list_investigation_evidence(session, case.id):
                            attached_evidence.append(
                                {
                                    "id": ev.id,
                                    "stance": ev.stance,
                                    "description": ev.description,
                                    "evidence_type": ev.evidence_type,
                                }
                            )

        if not readings:
            return {
                "machine_id": clean_id,
                "generated_count": 0,
                "persisted_new": 0,
                "updated_existing": 0,
                "recommendations": [],
                "message": f"No sensor readings stored for machine '{clean_id}'.",
            }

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
        dq = assess_data_quality(readings_df)
        anomalies = list_filtered_anomalies(machine_id=clean_id, database_url=database_url)

        candidates = generate_recommendations_from_telemetry(
            machine_id=clean_id,
            readings_df=readings_df,
            sensor_config=sensor_config,
            anomalies=anomalies,
            attached_evidence=attached_evidence,
            data_quality=dq,
            investigation_id=investigation_id,
        )

        persisted_new = 0
        updated_existing = 0
        stored_items: list[dict[str, Any]] = []

        if persist and candidates:
            with get_session(database_url=database_url) as session:
                for cand in candidates:
                    existing = repo.find_pending_recommendation(
                        session,
                        machine_id=clean_id,
                        rule_code=cand["rule_code"],
                    )
                    if existing is not None:
                        updated = repo.update_recommendation(
                            session,
                            existing.id,
                            detected_symptom=cand["detected_symptom"],
                            priority=cand["priority"],
                            evidence_strength=cand["evidence_strength"],
                            evidence_score=cand["evidence_score"],
                            possible_causes_json=cand["possible_causes"],
                            inspection_steps_json=cand["recommended_inspection_steps"],
                            suggested_action=cand["suggested_action"],
                            supporting_evidence_json=cand["supporting_evidence"],
                            safety_notice=cand["safety_notice"],
                            investigation_id=cand["investigation_id"],
                            anomaly_id=cand.get("anomaly_id"),
                        )
                        updated_existing += 1
                        stored_items.append(_serialize_recommendation(updated))
                    else:
                        created = repo.create_recommendation(
                            session,
                            machine_id=clean_id,
                            investigation_id=cand["investigation_id"],
                            anomaly_id=cand.get("anomaly_id"),
                            rule_code=cand["rule_code"],
                            detected_symptom=cand["detected_symptom"],
                            priority=cand["priority"],
                            evidence_strength=cand["evidence_strength"],
                            evidence_score=cand["evidence_score"],
                            possible_causes=cand["possible_causes"],
                            inspection_steps=cand["recommended_inspection_steps"],
                            suggested_action=cand["suggested_action"],
                            supporting_evidence=cand["supporting_evidence"],
                            safety_notice=cand["safety_notice"],
                        )
                        persisted_new += 1
                        stored_items.append(_serialize_recommendation(created))
        else:
            stored_items = candidates

        return {
            "machine_id": clean_id,
            "generated_count": len(stored_items),
            "persisted_new": persisted_new,
            "updated_existing": updated_existing,
            "recommendations": stored_items,
            "message": (
                f"Evaluated {len(readings_df)} reading(s) and {len(anomalies)} anomaly record(s)."
                if stored_items
                else f"No abnormal sensor patterns or active anomalies detected for '{clean_id}'."
            ),
        }
    except RecommendationServiceError:
        raise
    except (AnomalyServiceError, SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise RecommendationServiceError(
            f"Failed to generate recommendations for '{clean_id}': {exc}"
        ) from exc


def generate_fleet_recommendations(
    *,
    persist: bool = True,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Generate/refresh advisory corrective recommendations across all enabled machines."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machines = repo.list_machines(session, enabled_only=True)

        total_generated = 0
        persisted_new = 0
        updated_existing = 0
        by_machine: dict[str, int] = {}
        for mach in machines:
            res = generate_recommendations_for_machine(
                mach.machine_id,
                persist=persist,
                database_url=database_url,
            )
            total_generated += res["generated_count"]
            persisted_new += res["persisted_new"]
            updated_existing += res["updated_existing"]
            by_machine[mach.machine_id] = res["generated_count"]

        return {
            "machines_evaluated": len(machines),
            "total_generated": total_generated,
            "persisted_new": persisted_new,
            "updated_existing": updated_existing,
            "by_machine": by_machine,
        }
    except RecommendationServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise RecommendationServiceError(f"Fleet recommendation generation failed: {exc}") from exc


def list_recommendations(
    *,
    machine_id: str | None = None,
    priority: str | None = None,
    confirmation_status: str | None = None,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Query persisted maintenance recommendations with optional filters."""
    clean_machine = machine_id.strip() if machine_id and machine_id.strip() else None
    clean_priority = priority.strip() if priority and priority.strip() else None
    clean_status = (
        confirmation_status.strip()
        if confirmation_status and confirmation_status.strip()
        else None
    )

    if clean_priority is not None and clean_priority not in VALID_PRIORITY_LEVELS:
        raise RecommendationServiceError(
            f"Invalid priority '{clean_priority}'. Must be one of: {', '.join(VALID_PRIORITY_LEVELS)}."
        )
    if clean_status is not None and clean_status not in VALID_CONFIRMATION_STATUSES:
        raise RecommendationServiceError(
            f"Invalid confirmation_status '{clean_status}'. "
            f"Must be one of: {', '.join(VALID_CONFIRMATION_STATUSES)}."
        )

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            rows = repo.list_recommendations(
                session,
                machine_id=clean_machine,
                priority=clean_priority,
                confirmation_status=clean_status,
            )
            return [_serialize_recommendation(r) for r in rows]
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise RecommendationServiceError(f"Failed to list recommendations: {exc}") from exc


def update_recommendation_confirmation(
    recommendation_id: int,
    *,
    confirmation_status: str,
    technician_name: str | None = None,
    technician_notes: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Record technician review decision, notes, and timestamp on a recommendation."""
    if confirmation_status not in VALID_CONFIRMATION_STATUSES:
        raise RecommendationServiceError(
            f"Invalid confirmation_status '{confirmation_status}'. "
            f"Must be one of: {', '.join(VALID_CONFIRMATION_STATUSES)}."
        )

    clean_tech = technician_name.strip() if technician_name and technician_name.strip() else None
    clean_notes = technician_notes.strip() if technician_notes and technician_notes.strip() else None
    confirmed_ts = (
        None if confirmation_status == "pending_review" else utc_now()
    )

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            updated = repo.update_recommendation(
                session,
                recommendation_id,
                confirmation_status=confirmation_status,
                technician_name=clean_tech,
                technician_notes=clean_notes,
                confirmed_at=confirmed_ts,
            )
            return _serialize_recommendation(updated)
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise RecommendationServiceError(
            f"Failed to update recommendation #{recommendation_id}: {exc}"
        ) from exc
