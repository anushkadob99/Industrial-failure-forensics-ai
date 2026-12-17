"""Audit logging service with automatic secret/password scrubbing."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from src.database import repository as repo
from src.database.connection import get_session, init_db

_SENSITIVE_KEY_TOKENS = ("password", "passwd", "secret", "token", "hash", "api_key", "credential")


class AuditServiceError(Exception):
    """Raised when audit log recording or querying fails."""


def sanitize_audit_metadata(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip any keys resembling passwords, tokens, or secrets recursively."""
    if not metadata:
        return None
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        lower_key = str(key).lower()
        if any(tok in lower_key for tok in _SENSITIVE_KEY_TOKENS):
            continue
        if isinstance(value, dict):
            cleaned[str(key)] = sanitize_audit_metadata(value)
        elif isinstance(value, list):
            cleaned[str(key)] = [
                sanitize_audit_metadata(item) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            cleaned[str(key)] = value
    return cleaned


def _to_utc(dt: datetime | None) -> datetime | None:
    """Normalize optional datetime to timezone-aware UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def record_audit_event(
    *,
    actor: str,
    role: str,
    action: str,
    entity_type: str,
    entity_id: str | int | None = None,
    metadata: dict[str, Any] | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Record a sanitized operational event in audit_logs."""
    try:
        init_db(database_url=database_url)
        safe_meta = sanitize_audit_metadata(metadata)
        with get_session(database_url=database_url) as session:
            entry = repo.create_audit_log(
                session,
                actor=actor,
                role=role,
                action=action,
                entity_type=entity_type,
                entity_id=str(entity_id) if entity_id is not None else None,
                metadata_json=safe_meta,
            )
            created_utc = _to_utc(entry.created_at)
            return {
                "id": entry.id,
                "actor": entry.actor,
                "role": entry.role,
                "action": entry.action,
                "entity_type": entry.entity_type,
                "entity_id": entry.entity_id or "-",
                "metadata": entry.metadata_json or {},
                "created_at": created_utc,
                "timestamp": (
                    created_utc.strftime("%Y-%m-%d %H:%M:%S UTC") if created_utc else "-"
                ),
            }
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise AuditServiceError(f"Failed to record audit log: {exc}") from exc


def list_audit_events(
    *,
    actor_user: dict[str, Any] | None,
    action: str | None = None,
    limit: int = 200,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Query audit logs cleanly; strictly restricted to Administrator role."""
    role = str((actor_user or {}).get("role") or "viewer").strip().lower()
    actor_name = str((actor_user or {}).get("username") or "anonymous").strip()
    if role != "admin":
        try:
            record_audit_event(
                actor=actor_name,
                role=role,
                action="access_denied",
                entity_type="audit_logs",
                metadata={"attempted_operation": "view_audit_logs"},
                database_url=database_url,
            )
        except AuditServiceError as exc:
            raise AuditServiceError(f"Permission denied (view_audit_logs); audit write note: {exc}") from exc
        raise PermissionError("Administrator role required to view audit logs.")

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            rows = repo.list_audit_logs(session, action=action, limit=limit)
        return [
            {
                "id": r.id,
                "timestamp": (
                    _to_utc(r.created_at).strftime("%Y-%m-%d %H:%M:%S UTC")
                    if r.created_at
                    else "-"
                ),
                "actor": r.actor,
                "role": r.role,
                "action": r.action,
                "entity_type": r.entity_type,
                "entity_id": r.entity_id or "-",
                "metadata": r.metadata_json or {},
            }
            for r in rows
        ]
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise AuditServiceError(f"Failed to list audit logs: {exc}") from exc
