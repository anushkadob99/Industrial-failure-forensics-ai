"""Phase 5 tests: Work Orders lifecycle, Maintenance History, RBAC, Audit Logs & PostgreSQL."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable
from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR, normalize_database_url
from src.database.models import Base
from src.services import (
    anomaly_service,
    audit_service,
    auth_service,
    investigation_service,
    monitoring_service,
    recommendation_service,
    work_order_service,
)


def test_postgresql_url_normalization_and_ddl_compilation() -> None:
    """PostgreSQL URLs normalize to psycopg v3 and all 13 ORM tables compile cleanly."""
    assert (
        normalize_database_url("postgres://u:p@db.example.com:5432/app")
        == "postgresql+psycopg://u:p@db.example.com:5432/app"
    )
    assert (
        normalize_database_url("postgresql://u:p@db.example.com:5432/app")
        == "postgresql+psycopg://u:p@db.example.com:5432/app"
    )
    assert normalize_database_url("sqlite:///local.db") == "sqlite:///local.db"

    pg_dialect = postgresql.dialect()
    compiled_ddl = [
        str(CreateTable(table).compile(dialect=pg_dialect))
        for table in Base.metadata.sorted_tables
    ]
    assert len(compiled_ddl) == 13
    assert any("CREATE TABLE work_orders" in ddl for ddl in compiled_ddl)
    assert any("CREATE TABLE audit_logs" in ddl for ddl in compiled_ddl)


def test_password_hashing_audit_scrubbing_and_env_bootstrap(
    monkeypatch, temp_db_url: str
) -> None:
    """Passwords use salted PBKDF2 digests and audit metadata strips all secrets cleanly."""
    h1 = auth_service.hash_password("Industrial#2026")
    h2 = auth_service.hash_password("Industrial#2026")
    assert h1 != h2
    assert h1.startswith("pbkdf2_sha256$")
    assert auth_service.verify_password("Industrial#2026", h1) is True
    assert auth_service.verify_password("wrong", h1) is False

    scrubbed = audit_service.sanitize_audit_metadata(
        {"machine_id": "M-101", "password": "leak", "api_token": "tok", "nested": {"secret_key": "x"}}
    )
    assert scrubbed == {"machine_id": "M-101", "nested": {}}

    monkeypatch.setenv("IFF_ADMIN_USER", "chief_admin")
    monkeypatch.setenv("IFF_ADMIN_PASSWORD", "StrongPass!99")
    created = auth_service.bootstrap_configured_users(database_url=temp_db_url)
    assert created == 1

    admin_session = auth_service.authenticate_user(
        "chief_admin", "StrongPass!99", database_url=temp_db_url
    )
    assert admin_session["role"] == "admin"
    assert admin_session["authenticated"] is True

    with pytest.raises(auth_service.AuthServiceError):
        auth_service.authenticate_user("chief_admin", "wrong_pw", database_url=temp_db_url)


def test_rbac_work_order_lifecycle_and_e2e_workflow_a(temp_db_url: str) -> None:
    """Full Workflow A + RBAC separation of duties + state machine transition guards."""
    # Provision users cleanly via initial admin actor
    admin = auth_service.create_user_account(
        username="admin_1",
        display_name="Site Admin",
        role="admin",
        password="AdminUser#1",
        enforce_actor=False,
        database_url=temp_db_url,
    )
    engineer = auth_service.create_user_account(
        username="eng_1",
        display_name="Reliability Eng",
        role="engineer",
        password="EngUser#1",
        actor_user=admin,
        database_url=temp_db_url,
    )
    technician = auth_service.create_user_account(
        username="tech_1",
        display_name="Field Tech",
        role="technician",
        password="TechUser#1",
        actor_user=admin,
        database_url=temp_db_url,
    )
    viewer = auth_service.default_viewer_session()

    # Seed telemetry -> Anomaly -> Investigation -> Recommendation
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    anomaly_service.detect_machine_anomalies("M-101", database_url=temp_db_url)
    start_ts = datetime(2026, 12, 1, 6, 0, tzinfo=UTC)
    case = investigation_service.create_case(
        machine_id="M-101",
        title="Workflow A Bearing Heat Case",
        incident_start=start_ts,
        incident_end=start_ts + timedelta(hours=14),
        database_url=temp_db_url,
    )
    recs = recommendation_service.generate_recommendations_for_machine(
        "M-101", investigation_id=case["id"], persist=True, database_url=temp_db_url
    )["recommendations"]
    assert recs

    # Viewer and Technician CANNOT create/assign work orders
    with pytest.raises(auth_service.AuthorizationError):
        work_order_service.create_work_order(
            machine_id="M-101",
            title="Unauthorized Viewer WO",
            actor_user=viewer,
            database_url=temp_db_url,
        )
    with pytest.raises(auth_service.AuthorizationError):
        work_order_service.create_work_order(
            machine_id="M-101",
            title="Unauthorized Tech WO",
            actor_user=technician,
            database_url=temp_db_url,
        )

    # Engineer creates Open work order linked to Case & Recommendation, then assigns to Technician
    wo = work_order_service.create_work_order(
        machine_id="M-101",
        title="Inspect coolant flow & bearing temperature",
        description="Follow LOTO checklist prior to inspection.",
        priority="High",
        investigation_id=case["id"],
        recommendation_id=recs[0]["id"],
        actor_user=engineer,
        database_url=temp_db_url,
    )
    assert wo["status"] == "Open"

    # Invalid skip directly from Open -> Verified rejected
    with pytest.raises(work_order_service.WorkOrderServiceError, match="Invalid status transition"):
        work_order_service.update_work_order_progress(
            wo["id"], status="Verified", actor_user=engineer, database_url=temp_db_url
        )

    wo = work_order_service.assign_work_order(
        wo["id"], assigned_to="tech_1", actor_user=engineer, database_url=temp_db_url
    )
    assert wo["status"] == "Assigned"

    # Engineer CANNOT execute technician task transitions (`update_assigned_tasks`)
    with pytest.raises(auth_service.AuthorizationError):
        work_order_service.update_work_order_progress(
            wo["id"], status="In Progress", actor_user=engineer, database_url=temp_db_url
        )

    # Technician starts and completes task -> automatically adds MaintenanceRecord
    wo = work_order_service.update_work_order_progress(
        wo["id"],
        status="In Progress",
        inspection_findings="Found strainer debris reducing cooling flow.",
        actor_user=technician,
        database_url=temp_db_url,
    )
    assert wo["status"] == "In Progress"

    wo = work_order_service.update_work_order_progress(
        wo["id"],
        status="Completed",
        maintenance_actions="Cleaned cooling strainer under LOTO and tested pressure.",
        completion_notes="Temperature stabilized below 62 C.",
        downtime_minutes=25.0,
        actor_user=technician,
        database_url=temp_db_url,
    )
    assert wo["status"] == "Completed"
    assert wo["completed_at"] is not None

    # Technician CANNOT verify own work; Engineer verifies it cleanly
    with pytest.raises(auth_service.AuthorizationError):
        work_order_service.update_work_order_progress(
            wo["id"], status="Verified", actor_user=technician, database_url=temp_db_url
        )
    wo = work_order_service.update_work_order_progress(
        wo["id"], status="Verified", actor_user=engineer, database_url=temp_db_url
    )
    assert wo["status"] == "Verified"
    assert wo["verified_by"] == "eng_1"

    # Maintenance History shows unified records across Maintenance Action, Work Order, Investigation, Anomaly
    hist = work_order_service.get_unified_maintenance_history(
        machine_id="M-101", database_url=temp_db_url
    )
    types_seen = {h["record_type"] for h in hist}
    assert {"Maintenance Action", "Work Order", "Investigation", "Anomaly"}.issubset(types_seen)

    # Only Admin can view audit logs; Viewer denied and logged
    with pytest.raises(PermissionError):
        audit_service.list_audit_events(actor_user=viewer, database_url=temp_db_url)
    logs = audit_service.list_audit_events(actor_user=admin, database_url=temp_db_url)
    actions = {row["action"] for row in logs}
    assert {"work_order_created", "work_order_assigned", "work_order_updated", "access_denied"}.issubset(actions)


def test_require_auth_toggle_and_work_order_history_pages_apptest(
    monkeypatch, temp_db_url: str
) -> None:
    """Public demo boots without login wall by default; REQUIRE_AUTH=true enforces login gate."""
    monkeypatch.setenv("DATABASE_URL", temp_db_url)
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)

    # Default REQUIRE_AUTH=false -> Work Orders and Maintenance History accessible read-only
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    at_wo = AppTest.from_file(
        str(BASE_DIR / "dashboard" / "pages" / "work_orders.py"), default_timeout=20
    ).run()
    assert not at_wo.exception
    assert any("Maintenance Work Orders" in t.value for t in at_wo.title)

    at_hist = AppTest.from_file(
        str(BASE_DIR / "dashboard" / "pages" / "maintenance_history.py"), default_timeout=20
    ).run()
    assert not at_hist.exception
    assert any("Maintenance History" in t.value for t in at_hist.title)

    # REQUIRE_AUTH=true -> main app presents login gate cleanly
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    at_locked = AppTest.from_file(
        str(BASE_DIR / "dashboard" / "app.py"), default_timeout=20
    ).run()
    assert not at_locked.exception
    assert any("Authenticated access mode" in w.value for w in at_locked.warning)
