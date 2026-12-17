"""Authentication, PBKDF2-HMAC-SHA256 hashing, and RBAC permission enforcement."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from src.database import repository as repo
from src.database.connection import get_session, init_db
from src.services.audit_service import AuditServiceError, record_audit_event

VALID_ROLES: tuple[str, ...] = ("admin", "engineer", "technician", "viewer")

ROLE_DISPLAY_NAMES: dict[str, str] = {
    "admin": "Administrator",
    "engineer": "Maintenance Engineer",
    "technician": "Technician",
    "viewer": "Viewer",
}

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "view_dashboard": frozenset({"admin", "engineer", "technician", "viewer"}),
    "view_investigations": frozenset({"admin", "engineer", "technician", "viewer"}),
    "create_recommendations": frozenset({"admin", "engineer"}),
    "assign_work_orders": frozenset({"admin", "engineer"}),
    "update_assigned_tasks": frozenset({"admin", "technician"}),
    "verify_work_order": frozenset({"admin", "engineer"}),
    "manage_users": frozenset({"admin"}),
    "view_audit_logs": frozenset({"admin"}),
}

_PBKDF2_ITERATIONS = 200_000


class AuthServiceError(Exception):
    """Raised on authentication validation or persistence failures."""


class AuthorizationError(PermissionError):
    """Raised when the active role lacks permission for a protected operation."""


def hash_password(password: str, *, salt_hex: str | None = None) -> str:
    """Hash a password with per-user cryptographic salt using PBKDF2-HMAC-SHA256."""
    if not password or len(password) < 6:
        raise AuthServiceError("Password must be at least 6 characters long.")
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification of plaintext password against stored PBKDF2 digest."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, iterations
    )
    return hmac.compare_digest(candidate, expected)


def _read_auth_secrets() -> dict[str, Any]:
    """Read optional st.secrets['auth'] cleanly without crashing when unconfigured."""
    try:
        import streamlit as st

        sec = st.secrets.get("auth", {}) if hasattr(st, "secrets") else {}
        return dict(sec) if isinstance(sec, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def is_auth_required() -> bool:
    """Return True only when REQUIRE_AUTH env var or st.secrets['auth']['require_auth'] is enabled."""
    env_flag = os.getenv("REQUIRE_AUTH")
    if env_flag is not None and env_flag.strip() != "":
        return env_flag.strip().lower() in {"1", "true", "yes"}
    sec = _read_auth_secrets()
    raw = sec.get("require_auth", False)
    return bool(raw) if isinstance(raw, bool) else str(raw).lower() in {"1", "true", "yes"}


def default_viewer_session() -> dict[str, Any]:
    """Return anonymous read-only Viewer session used when REQUIRE_AUTH=false."""
    return {
        "username": "demo_viewer",
        "display_name": "Demo Viewer (Read-Only)",
        "role": "viewer",
        "authenticated": False,
    }


def has_permission(role: str | None, operation: str) -> bool:
    """Return True if role is explicitly granted operation."""
    allowed = ROLE_PERMISSIONS.get(operation)
    if not allowed or not role:
        return False
    return role.strip().lower() in allowed


def require_permission(
    actor_user: dict[str, Any] | None,
    operation: str,
    *,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Enforce RBAC policy on protected service operations and log denials."""
    user = actor_user or default_viewer_session()
    role = str(user.get("role") or "viewer").strip().lower()
    username = str(user.get("username") or "demo_viewer").strip().lower()

    if is_auth_required() and not user.get("authenticated", False):
        raise AuthorizationError(
            "Authentication is required (REQUIRE_AUTH=true). Sign in before performing actions."
        )

    if not has_permission(role, operation):
        try:
            record_audit_event(
                actor=username,
                role=role,
                action="access_denied",
                entity_type="rbac",
                metadata={"operation": operation},
                database_url=database_url,
            )
        except AuditServiceError:
            pass
        raise AuthorizationError(
            f"Role '{ROLE_DISPLAY_NAMES.get(role, role)}' is not permitted to perform '{operation}'."
        )
    return user


def _load_env_configured_users() -> list[dict[str, str]]:
    """Load optional externally configured accounts from env vars or Streamlit secrets."""
    users: list[dict[str, str]] = []
    admin_u = (os.getenv("IFF_ADMIN_USER") or "").strip()
    admin_p = os.getenv("IFF_ADMIN_PASSWORD") or ""
    if admin_u and admin_p:
        users.append(
            {
                "username": admin_u.lower(),
                "display_name": "Configured Administrator",
                "role": "admin",
                "password": admin_p,
            }
        )

    raw_json = os.getenv("IFF_USERS_JSON")
    if raw_json and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and item.get("username"):
                        users.append(item)
        except json.JSONDecodeError:
            pass

    sec = _read_auth_secrets()
    sec_users = sec.get("users")
    if isinstance(sec_users, list):
        for item in sec_users:
            if isinstance(item, dict) and item.get("username"):
                users.append(item)
    return users


def bootstrap_configured_users(*, database_url: str | None = None) -> int:
    """Provision any externally configured users cleanly as salted hashes into app_users."""
    configured = _load_env_configured_users()
    if not configured:
        return 0
    created_count = 0
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            for item in configured:
                uname = str(item["username"]).strip().lower()
                role = str(item.get("role") or "viewer").strip().lower()
                if role not in VALID_ROLES:
                    continue
                if repo.get_app_user_by_username(session, uname) is not None:
                    continue
                if item.get("password_hash"):
                    pw_hash = str(item["password_hash"])
                elif item.get("password"):
                    pw_hash = hash_password(str(item["password"]))
                else:
                    continue
                repo.create_app_user(
                    session,
                    username=uname,
                    display_name=str(item.get("display_name") or uname),
                    role=role,
                    password_hash=pw_hash,
                    active=True,
                )
                created_count += 1
        return created_count
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise AuthServiceError(f"Failed to bootstrap configured users: {exc}") from exc


def create_user_account(
    *,
    username: str,
    display_name: str,
    role: str,
    password: str,
    actor_user: dict[str, Any] | None = None,
    enforce_actor: bool = True,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Create a user account with salted PBKDF2 password hash (Admin-only when enforced)."""
    if enforce_actor:
        actor = require_permission(actor_user, "manage_users", database_url=database_url)
    else:
        actor = actor_user or {"username": "system_bootstrap", "role": "admin"}

    clean_user = username.strip().lower()
    clean_role = role.strip().lower()
    if not clean_user or len(clean_user) < 3:
        raise AuthServiceError("Username must be at least 3 characters.")
    if clean_role not in VALID_ROLES:
        raise AuthServiceError(
            f"Invalid role '{role}'. Expected one of: {', '.join(VALID_ROLES)}."
        )
    pw_hash = hash_password(password)

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            created = repo.create_app_user(
                session,
                username=clean_user,
                display_name=display_name.strip() or clean_user,
                role=clean_role,
                password_hash=pw_hash,
                active=True,
            )
            result_payload = {
                "id": created.id,
                "username": created.username,
                "display_name": created.display_name,
                "role": created.role,
                "active": created.active,
            }
        record_audit_event(
            actor=str(actor.get("username") or "system"),
            role=str(actor.get("role") or "admin"),
            action="user_created",
            entity_type="app_user",
            entity_id=result_payload["username"],
            metadata={"assigned_role": result_payload["role"]},
            database_url=database_url,
        )
        return result_payload
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise AuthServiceError(f"Failed to create user '{clean_user}': {exc}") from exc


def authenticate_user(
    username: str,
    password: str,
    *,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Authenticate credentials against salted DB hashes or external secrets/env config."""
    clean_user = username.strip().lower()
    if not clean_user or not password:
        raise AuthServiceError("Username and password are required.")

    bootstrap_configured_users(database_url=database_url)

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            user = repo.get_app_user_by_username(session, clean_user)
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise AuthServiceError(f"Authentication lookup failed: {exc}") from exc

    if user is None or not user.active or not verify_password(password, user.password_hash):
        try:
            record_audit_event(
                actor=clean_user,
                role="anonymous",
                action="login_failed",
                entity_type="auth_session",
                entity_id=clean_user,
                database_url=database_url,
            )
        except AuditServiceError:
            pass
        raise AuthServiceError("Invalid username, password, or inactive account.")

    try:
        record_audit_event(
            actor=user.username,
            role=user.role,
            action="login_success",
            entity_type="auth_session",
            entity_id=user.username,
            database_url=database_url,
        )
    except AuditServiceError:
        pass

    return {
        "username": user.username,
        "display_name": user.display_name,
        "role": user.role,
        "authenticated": True,
    }


def list_user_accounts(
    *,
    actor_user: dict[str, Any] | None,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """List user metadata without password hashes (Admin-only)."""
    require_permission(actor_user, "manage_users", database_url=database_url)
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            users = repo.list_app_users(session)
        return [
            {
                "id": u.id,
                "username": u.username,
                "display_name": u.display_name,
                "role": u.role,
                "active": u.active,
            }
            for u in users
        ]
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise AuthServiceError(f"Failed to list users: {exc}") from exc


def update_user_role(
    *,
    actor_user: dict[str, Any] | None,
    username: str,
    role: str | None = None,
    active: bool | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Update role or activation status for an existing user (Admin-only)."""
    actor = require_permission(actor_user, "manage_users", database_url=database_url)
    updates: dict[str, Any] = {}
    if role is not None:
        clean_role = role.strip().lower()
        if clean_role not in VALID_ROLES:
            raise AuthServiceError(f"Invalid role '{role}'.")
        updates["role"] = clean_role
    if active is not None:
        updates["active"] = bool(active)
    if not updates:
        raise AuthServiceError("No user updates provided.")

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            updated = repo.update_app_user(session, username, **updates)
        record_audit_event(
            actor=str(actor.get("username") or "admin"),
            role=str(actor.get("role") or "admin"),
            action="user_updated",
            entity_type="app_user",
            entity_id=updated.username,
            metadata=updates,
            database_url=database_url,
        )
        return {
            "id": updated.id,
            "username": updated.username,
            "display_name": updated.display_name,
            "role": updated.role,
            "active": updated.active,
        }
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise AuthServiceError(f"Failed to update user '{username}': {exc}") from exc
