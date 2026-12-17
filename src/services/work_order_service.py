"""Maintenance work order orchestration, RBAC transition validation, and history view."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from src.database import repository as repo
from src.database.connection import get_session, init_db
from src.database.models import utc_now
from src.forensics.recommendations import VALID_PRIORITY_LEVELS
from src.services.audit_service import record_audit_event
from src.services.auth_service import require_permission

WORK_ORDER_STATUSES: tuple[str, ...] = (
    "Open",
    "Assigned",
    "In Progress",
    "Completed",
    "Verified",
)

ALLOWED_WORK_ORDER_TRANSITIONS: dict[str, frozenset[str]] = {
    "Open": frozenset({"Open", "Assigned", "In Progress"}),
    "Assigned": frozenset({"Assigned", "Open", "In Progress"}),
    "In Progress": frozenset({"In Progress", "Assigned", "Completed"}),
    "Completed": frozenset({"Completed", "In Progress", "Verified"}),
    "Verified": frozenset({"Verified"}),
}


class WorkOrderServiceError(Exception):
    """Raised when work order validation, status transition, or persistence fails."""


def _to_utc(dt: datetime | None) -> datetime | None:
    """Normalize optional datetime to timezone-aware UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _serialize_work_order(wo: Any) -> dict[str, Any]:
    """Serialize WorkOrder ORM entity to dictionary cleanly."""
    created_utc = _to_utc(wo.created_at)
    updated_utc = _to_utc(wo.updated_at)
    completed_utc = _to_utc(wo.completed_at)
    verified_utc = _to_utc(wo.verified_at)
    return {
        "id": wo.id,
        "machine_id": wo.machine_id,
        "investigation_id": wo.investigation_id,
        "recommendation_id": wo.recommendation_id,
        "title": wo.title,
        "description": wo.description or "",
        "priority": wo.priority,
        "status": wo.status,
        "assigned_to": wo.assigned_to or "",
        "created_by": wo.created_by,
        "inspection_findings": wo.inspection_findings or "",
        "maintenance_actions": wo.maintenance_actions or "",
        "completion_notes": wo.completion_notes or "",
        "verified_by": wo.verified_by or "",
        "verified_at": verified_utc,
        "completed_at": completed_utc,
        "created_at": created_utc,
        "created_at_str": (
            created_utc.strftime("%Y-%m-%d %H:%M UTC") if created_utc else "-"
        ),
        "updated_at": updated_utc,
    }


def create_work_order(
    *,
    machine_id: str,
    title: str,
    description: str | None = None,
    priority: str = "Medium",
    assigned_to: str | None = None,
    investigation_id: int | None = None,
    recommendation_id: int | None = None,
    actor_user: dict[str, Any] | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Create a new maintenance work order (Admin or Maintenance Engineer)."""
    actor = require_permission(actor_user, "assign_work_orders", database_url=database_url)

    clean_machine = machine_id.strip() if machine_id else ""
    clean_title = title.strip() if title else ""
    if not clean_machine or not clean_title:
        raise WorkOrderServiceError("Both machine_id and work order title are required.")
    if priority not in VALID_PRIORITY_LEVELS:
        raise WorkOrderServiceError(
            f"Invalid priority '{priority}'. Must be one of: {', '.join(VALID_PRIORITY_LEVELS)}."
        )

    clean_assignee = assigned_to.strip() if assigned_to and assigned_to.strip() else None
    initial_status = "Assigned" if clean_assignee else "Open"

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            if repo.get_machine(session, clean_machine) is None:
                raise WorkOrderServiceError(f"Machine '{clean_machine}' not found.")
            if investigation_id is not None and repo.get_investigation(session, investigation_id) is None:
                raise WorkOrderServiceError(f"Investigation #{investigation_id} not found.")
            if recommendation_id is not None and repo.get_recommendation(session, recommendation_id) is None:
                raise WorkOrderServiceError(f"Recommendation #{recommendation_id} not found.")

            wo = repo.create_work_order(
                session,
                machine_id=clean_machine,
                title=clean_title,
                description=description.strip() if description else None,
                priority=priority,
                status=initial_status,
                assigned_to=clean_assignee,
                created_by=str(actor.get("username") or "system"),
                investigation_id=investigation_id,
                recommendation_id=recommendation_id,
            )

        record_audit_event(
            actor=str(actor.get("username") or "system"),
            role=str(actor.get("role") or "engineer"),
            action="work_order_created",
            entity_type="work_order",
            entity_id=wo.id,
            metadata={
                "machine_id": clean_machine,
                "priority": priority,
                "status": initial_status,
                "assigned_to": clean_assignee,
            },
            database_url=database_url,
        )
        return _serialize_work_order(wo)
    except WorkOrderServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise WorkOrderServiceError(f"Failed to create work order: {exc}") from exc


def assign_work_order(
    work_order_id: int,
    *,
    assigned_to: str,
    priority: str | None = None,
    actor_user: dict[str, Any] | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Assign a work order to a technician (Admin or Maintenance Engineer)."""
    actor = require_permission(actor_user, "assign_work_orders", database_url=database_url)
    clean_assignee = assigned_to.strip() if assigned_to else ""
    if not clean_assignee:
        raise WorkOrderServiceError("assigned_to technician name cannot be empty.")
    if priority is not None and priority not in VALID_PRIORITY_LEVELS:
        raise WorkOrderServiceError(f"Invalid priority '{priority}'.")

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            existing = repo.get_work_order(session, work_order_id)
            if existing is None:
                raise WorkOrderServiceError(f"Work order #{work_order_id} not found.")
            next_status = "Assigned" if existing.status == "Open" else existing.status
            if next_status not in ALLOWED_WORK_ORDER_TRANSITIONS.get(existing.status, set()):
                raise WorkOrderServiceError(
                    f"Cannot assign work order in status '{existing.status}'."
                )
            updates: dict[str, Any] = {
                "assigned_to": clean_assignee,
                "status": next_status,
            }
            if priority is not None:
                updates["priority"] = priority
            updated = repo.update_work_order(session, work_order_id, **updates)

        record_audit_event(
            actor=str(actor.get("username") or "system"),
            role=str(actor.get("role") or "engineer"),
            action="work_order_assigned",
            entity_type="work_order",
            entity_id=work_order_id,
            metadata={"assigned_to": clean_assignee, "status": updated.status},
            database_url=database_url,
        )
        return _serialize_work_order(updated)
    except WorkOrderServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise WorkOrderServiceError(f"Failed to assign work order #{work_order_id}: {exc}") from exc


def update_work_order_progress(
    work_order_id: int,
    *,
    status: str | None = None,
    inspection_findings: str | None = None,
    maintenance_actions: str | None = None,
    completion_notes: str | None = None,
    downtime_minutes: float = 0.0,
    actor_user: dict[str, Any] | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Update work order execution, findings, completion, or engineer verification."""
    if status is not None and status not in WORK_ORDER_STATUSES:
        raise WorkOrderServiceError(
            f"Invalid work order status '{status}'. Must be one of: {', '.join(WORK_ORDER_STATUSES)}."
        )

    required_op = (
        "verify_work_order" if status == "Verified" else "update_assigned_tasks"
    )
    actor = require_permission(actor_user, required_op, database_url=database_url)

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            wo = repo.get_work_order(session, work_order_id)
            if wo is None:
                raise WorkOrderServiceError(f"Work order #{work_order_id} not found.")

            updates: dict[str, Any] = {}
            now_dt = utc_now()
            transitioned_to_completed = False

            if status is not None and status != wo.status:
                allowed_next = ALLOWED_WORK_ORDER_TRANSITIONS.get(wo.status, frozenset())
                if status not in allowed_next:
                    raise WorkOrderServiceError(
                        f"Invalid status transition from '{wo.status}' to '{status}'."
                    )
                if status == "Assigned" and not wo.assigned_to:
                    raise WorkOrderServiceError(
                        "Cannot move work order to 'Assigned' without assigning a technician."
                    )
                updates["status"] = status
                if status == "Completed":
                    updates["completed_at"] = now_dt
                    transitioned_to_completed = True
                elif status == "Verified":
                    updates["verified_by"] = str(actor.get("username") or "engineer")
                    updates["verified_at"] = now_dt

            if inspection_findings is not None:
                updates["inspection_findings"] = inspection_findings.strip() or None
            if maintenance_actions is not None:
                updates["maintenance_actions"] = maintenance_actions.strip() or None
            if completion_notes is not None:
                updates["completion_notes"] = completion_notes.strip() or None

            updated = repo.update_work_order(session, work_order_id, **updates)

            # Record maintenance history audit entry whenever work order completes
            if transitioned_to_completed:
                action_text = f"[WO #{updated.id}] {updated.title}"
                notes_parts = [
                    p
                    for p in [
                        updated.maintenance_actions,
                        updated.inspection_findings,
                        updated.completion_notes,
                    ]
                    if p
                ]
                repo.create_maintenance_record(
                    session,
                    machine_id=updated.machine_id,
                    event_date=now_dt,
                    action=action_text[:150],
                    notes=" | ".join(notes_parts) if notes_parts else "Work order completed.",
                    downtime_minutes=max(0.0, float(downtime_minutes or 0.0)),
                )

        record_audit_event(
            actor=str(actor.get("username") or "technician"),
            role=str(actor.get("role") or "technician"),
            action="work_order_updated",
            entity_type="work_order",
            entity_id=work_order_id,
            metadata={"new_status": updated.status},
            database_url=database_url,
        )
        return _serialize_work_order(updated)
    except WorkOrderServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise WorkOrderServiceError(
            f"Failed to update work order #{work_order_id}: {exc}"
        ) from exc


def list_work_orders(
    *,
    machine_id: str | None = None,
    status: str | None = None,
    priority: str | None = None,
    assigned_to: str | None = None,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Query persisted work orders with optional machine, status, priority, assignee filters."""
    clean_machine = machine_id.strip() if machine_id and machine_id.strip() else None
    clean_status = status.strip() if status and status.strip() else None
    clean_priority = priority.strip() if priority and priority.strip() else None
    clean_assignee = assigned_to.strip() if assigned_to and assigned_to.strip() else None

    if clean_status is not None and clean_status not in WORK_ORDER_STATUSES:
        raise WorkOrderServiceError(f"Invalid work order status filter '{clean_status}'.")
    if clean_priority is not None and clean_priority not in VALID_PRIORITY_LEVELS:
        raise WorkOrderServiceError(f"Invalid work order priority filter '{clean_priority}'.")

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            rows = repo.list_work_orders(
                session,
                machine_id=clean_machine,
                status=clean_status,
                priority=clean_priority,
                assigned_to=clean_assignee,
            )
            return [_serialize_work_order(r) for r in rows]
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise WorkOrderServiceError(f"Failed to list work orders: {exc}") from exc


def get_unified_maintenance_history(
    *,
    machine_id: str | None = None,
    record_type: str | None = None,
    search_query: str | None = None,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Aggregate maintenance records, work orders, investigations, and anomalies per machine."""
    clean_machine = machine_id.strip() if machine_id and machine_id.strip() else None
    q_norm = search_query.strip().lower() if search_query and search_query.strip() else None

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            maint_rows = repo.list_maintenance_records(session, machine_id=clean_machine)
            wo_rows = repo.list_work_orders(session, machine_id=clean_machine)
            inv_rows = repo.list_investigations(session, machine_id=clean_machine)
            anom_rows = repo.list_anomalies(
                session, machine_id=clean_machine, only_flagged=True
            )
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise WorkOrderServiceError(f"Failed to aggregate maintenance history: {exc}") from exc

    timeline: list[dict[str, Any]] = []
    for m in maint_rows:
        dt = _to_utc(m.event_date)
        timeline.append(
            {
                "timestamp": dt,
                "date": dt.strftime("%Y-%m-%d %H:%M UTC") if dt else "-",
                "machine_id": m.machine_id,
                "record_type": "Maintenance Action",
                "record_id": f"MAINT-{m.id}",
                "title_or_action": m.action,
                "status": f"Downtime {m.downtime_minutes:.0f} min",
                "details": m.notes or "",
            }
        )
    for wo in wo_rows:
        dt = _to_utc(wo.completed_at or wo.updated_at or wo.created_at)
        details = " | ".join(
            part
            for part in [
                f"Assignee: {wo.assigned_to}" if wo.assigned_to else None,
                f"Findings: {wo.inspection_findings}" if wo.inspection_findings else None,
                f"Actions: {wo.maintenance_actions}" if wo.maintenance_actions else None,
                f"Notes: {wo.completion_notes}" if wo.completion_notes else None,
            ]
            if part
        )
        timeline.append(
            {
                "timestamp": dt,
                "date": dt.strftime("%Y-%m-%d %H:%M UTC") if dt else "-",
                "machine_id": wo.machine_id,
                "record_type": "Work Order",
                "record_id": f"WO-{wo.id}",
                "title_or_action": wo.title,
                "status": f"{wo.status} ({wo.priority})",
                "details": details or wo.description or "",
            }
        )
    for inv in inv_rows:
        dt = _to_utc(inv.updated_at or inv.created_at)
        timeline.append(
            {
                "timestamp": dt,
                "date": dt.strftime("%Y-%m-%d %H:%M UTC") if dt else "-",
                "machine_id": inv.machine_id,
                "record_type": "Investigation",
                "record_id": f"CASE-{inv.id}",
                "title_or_action": inv.title,
                "status": inv.status,
                "details": inv.observed_symptoms or inv.notes or "",
            }
        )
    for anom in anom_rows:
        dt = _to_utc(anom.timestamp)
        timeline.append(
            {
                "timestamp": dt,
                "date": dt.strftime("%Y-%m-%d %H:%M UTC") if dt else "-",
                "machine_id": anom.machine_id,
                "record_type": "Anomaly",
                "record_id": f"ANOM-{anom.id}",
                "title_or_action": f"Score {anom.anomaly_score:.4f} ({anom.detector_version})",
                "status": anom.review_status,
                "details": anom.reviewer_notes or "",
            }
        )

    if record_type and record_type != "All":
        timeline = [item for item in timeline if item["record_type"] == record_type]
    if q_norm:
        timeline = [
            item
            for item in timeline
            if q_norm in item["machine_id"].lower()
            or q_norm in item["title_or_action"].lower()
            or q_norm in item["details"].lower()
            or q_norm in item["record_id"].lower()
            or q_norm in item["status"].lower()
        ]

    timeline.sort(
        key=lambda item: item["timestamp"] or datetime.min.replace(tzinfo=UTC),
        reverse=True,
    )
    return timeline
