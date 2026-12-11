"""Investigation case management and forensic workflow service."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from src.database import repository as repo
from src.database.connection import get_session, init_db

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
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """List investigation cases filtered optionally by machine and status."""
    if status is not None and status not in VALID_CASE_STATUSES:
        raise InvestigationServiceError(
            f"Invalid filter status '{status}'."
        )
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            rows = repo.list_investigations(
                session, machine_id=machine_id, status=status
            )
            return [_serialize_case(r) for r in rows]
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
