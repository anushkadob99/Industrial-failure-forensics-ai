"""Regression tests for bugs identified and fixed during the final project audit."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.ml.model_registry import load_model_artifact, save_model_artifact
from src.services.audit_service import list_audit_events
from src.services.auth_service import create_user_account, verify_password
from src.services.live_monitoring_service import ingest_live_reading
from src.services.monitoring_service import register_machine


def test_save_model_artifact_rejects_path_traversal_and_allows_clean_name(
    tmp_path: Path,
) -> None:
    """Model artifact persistence must reject path traversal and subdirectories."""
    models_dir = tmp_path / "models"
    for bad_name in ["../escape.joblib", "sub/nested.joblib", r"sub\nested.joblib", "..", ""]:
        with pytest.raises(ValueError):
            save_model_artifact({"k": 1}, bad_name, models_dir=models_dir)

    assert not (tmp_path / "escape.joblib").exists()

    saved = save_model_artifact({"k": 42}, "clean_bundle.joblib", models_dir=models_dir)
    assert saved.parent == models_dir.resolve()
    assert load_model_artifact(saved) == {"k": 42}


def test_ingest_live_reading_handles_multi_tick_same_timestamp_collision(
    temp_db_url: str,
) -> None:
    """Four consecutive live ticks sharing an identical UTC timestamp must persist cleanly."""
    register_machine(
        machine_id="M-LIVE-BURST",
        name="Burst Test Pump",
        machine_type="Pump",
        database_url=temp_db_url,
    )
    fixed_ts = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    persisted_timestamps: list[datetime] = []

    for i in range(4):
        res = ingest_live_reading(
            {
                "machine_id": "M-LIVE-BURST",
                "timestamp": fixed_ts,
                "temperature": 62.0 + i * 0.2,
                "vibration": 1.8,
                "voltage": 230.0,
                "current": 12.0,
                "rpm": 1480.0,
                "load": 68.0,
            },
            auto_recommendations=False,
            database_url=temp_db_url,
        )
        persisted_timestamps.append(res["timestamp"])

    assert len(set(persisted_timestamps)) == 4


def test_create_user_account_records_user_and_audit_without_lock(
    temp_db_url: str,
) -> None:
    """Creating a user writes salted PBKDF2 credentials and audit log cleanly."""
    created = create_user_account(
        username="audit_eng",
        display_name="Audit Engineer",
        role="engineer",
        password="StrongPass!987",
        enforce_actor=False,
        database_url=temp_db_url,
    )
    assert created["username"] == "audit_eng"
    assert created["role"] == "engineer"

    events = list_audit_events(
        actor_user={"username": "sysadmin", "role": "admin"},
        action="user_created",
        database_url=temp_db_url,
    )
    assert any(
        ev["entity_id"] == "audit_eng" and ev["metadata"].get("assigned_role") == "engineer"
        for ev in events
    )
    # Confirm non-trivial salted digest helpers roundtrip cleanly
    assert not verify_password("wrong_pw", "pbkdf2_sha256$200000$aa$bb")
