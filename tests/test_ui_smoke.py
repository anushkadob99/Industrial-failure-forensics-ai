"""Smoke and service integration tests for the Streamlit dashboard (Issue #6)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR
from src.services import monitoring_service
from src.services.monitoring_service import MonitoringServiceError

APP_PATH = str(BASE_DIR / "dashboard" / "app.py")


def test_compute_freshness_status_boundaries() -> None:
    """Freshness labels distinguish NO DATA, LIVE, RECENT, and STALE."""
    now = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
    assert monitoring_service.compute_freshness_status(None, reference_time=now) == "NO DATA"
    assert (
        monitoring_service.compute_freshness_status(
            now - timedelta(minutes=5), reference_time=now
        )
        == "LIVE"
    )
    assert (
        monitoring_service.compute_freshness_status(
            now - timedelta(hours=3), reference_time=now
        )
        == "RECENT"
    )
    assert (
        monitoring_service.compute_freshness_status(
            now - timedelta(days=5), reference_time=now
        )
        == "STALE"
    )


def test_monitoring_service_empty_and_seeded_overview(temp_db_url: str) -> None:
    """Overview service handles empty DB and seeded synthetic demo DB cleanly."""
    empty = monitoring_service.get_fleet_overview(database_url=temp_db_url)
    assert empty["total_machines"] == 0
    assert empty["machines_with_readings"] == 0
    assert empty["freshness_status"] == "NO DATA"
    assert empty["contains_synthetic_data"] is False
    assert empty["machine_rows"] == []

    seed_res = monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    assert seed_res["readings_inserted"] > 0

    seeded = monitoring_service.get_fleet_overview(database_url=temp_db_url)
    assert seeded["total_machines"] == 4
    assert seeded["machines_with_readings"] == 4
    assert seeded["contains_synthetic_data"] is True
    assert seeded["latest_import"]["source_label"] == "synthetic_demo"

    df = monitoring_service.get_recent_sensor_summary(
        "M-101", limit=30, database_url=temp_db_url
    )
    assert len(df) == 30
    assert {"timestamp", "temperature", "vibration", "voltage"}.issubset(df.columns)


def test_streamlit_app_boots_on_empty_and_seeded_db(
    monkeypatch, tmp_path: Path
) -> None:
    """Streamlit AppTest renders Fleet Overview cleanly for empty and seeded DBs."""
    db_url = f"sqlite:///{(tmp_path / 'ui_smoke.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    app_empty = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not app_empty.exception
    assert any("Fleet Overview" in t.value for t in app_empty.title)
    assert any("No machine sensor data" in i.value for i in app_empty.info)

    # Seed via service and verify dashboard renders fleet table & synthetic warning
    monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)
    app_seeded = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not app_seeded.exception
    assert any("SYNTHETIC DEMO DATA ACTIVE" in w.value for w in app_seeded.warning)
    assert len(app_seeded.dataframe) == 1
    assert len(app_seeded.dataframe[0].value) == 4


def test_monitoring_service_handles_invalid_db_url(monkeypatch) -> None:
    """Invalid DATABASE_URL raises MonitoringServiceError and UI renders error."""
    with pytest.raises(MonitoringServiceError):
        monitoring_service.get_fleet_overview(database_url="invalid://db/url")

    monkeypatch.setenv("DATABASE_URL", "invalid://db/url")
    app_err = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not app_err.exception
    assert any("Database initialization error" in e.value for e in app_err.error)


def test_data_upload_page_smoke_renders(monkeypatch, tmp_path: Path) -> None:
    """CSV Upload & Preview page renders without errors."""
    db_url = f"sqlite:///{(tmp_path / 'upload_ui.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    upload_page = str(BASE_DIR / "dashboard" / "pages" / "data_upload.py")
    app_upload = AppTest.from_file(upload_page, default_timeout=10).run()
    assert not app_upload.exception
    assert any("CSV Sensor Data Upload" in t.value for t in app_upload.title)


def test_machines_and_monitoring_pages_smoke_render(
    monkeypatch, tmp_path: Path
) -> None:
    """Machine Registry and Sensor Monitoring pages render on empty and seeded DBs."""
    db_url = f"sqlite:///{(tmp_path / 'mon_ui.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    machines_page = str(BASE_DIR / "dashboard" / "pages" / "machines.py")
    monitoring_page = str(BASE_DIR / "dashboard" / "pages" / "monitoring.py")

    app_m_empty = AppTest.from_file(machines_page, default_timeout=10).run()
    assert not app_m_empty.exception
    app_mon_empty = AppTest.from_file(monitoring_page, default_timeout=10).run()
    assert not app_mon_empty.exception

    monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)
    app_m_seeded = AppTest.from_file(machines_page, default_timeout=10).run()
    assert not app_m_seeded.exception
    assert len(app_m_seeded.dataframe) == 1

    app_mon_seeded = AppTest.from_file(monitoring_page, default_timeout=10).run()
    assert not app_mon_seeded.exception
    assert any("SYNTHETIC DEMO DATA ACTIVE" in w.value for w in app_mon_seeded.warning)


def test_anomaly_analysis_page_smoke_renders(monkeypatch, tmp_path: Path) -> None:
    """Anomaly Detection page renders cleanly and distinguishes anomaly from fault."""
    db_url = f"sqlite:///{(tmp_path / 'anom_ui.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)
    anom_page = str(BASE_DIR / "dashboard" / "pages" / "anomaly_analysis.py")
    app_anom = AppTest.from_file(anom_page, default_timeout=10).run()
    assert not app_anom.exception
    assert any("Statistical Anomaly != Confirmed Fault" in i.value for i in app_anom.info)
    assert any("0.60" in i.value for i in app_anom.info)


def test_investigations_page_smoke_renders(monkeypatch, tmp_path: Path) -> None:
    """Failure Investigations page renders cleanly on seeded DB."""
    db_url = f"sqlite:///{(tmp_path / 'inv_ui.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)
    inv_page = str(BASE_DIR / "dashboard" / "pages" / "investigations.py")
    app_inv = AppTest.from_file(inv_page, default_timeout=10).run()
    assert not app_inv.exception
    assert any("Failure Investigations" in t.value for t in app_inv.title)


def test_event_timeline_page_smoke_renders(monkeypatch, tmp_path: Path) -> None:
    """Event Timeline page renders cleanly with and without cases."""
    db_url = f"sqlite:///{(tmp_path / 'tl_ui.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)
    tl_page = str(BASE_DIR / "dashboard" / "pages" / "event_timeline.py")
    app_tl = AppTest.from_file(tl_page, default_timeout=10).run()
    assert not app_tl.exception
    assert any("Event Reconstruction Timeline" in t.value for t in app_tl.title)


def test_auto_seed_demo_flag_and_sidebar_storage_notice(
    monkeypatch, tmp_path: Path
) -> None:
    """AUTO_SEED_DEMO=true seeds empty ephemeral DB on startup with synthetic notice."""
    db_url = f"sqlite:///{(tmp_path / 'cloud_boot.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("AUTO_SEED_DEMO", "true")
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not app.exception
    assert any("SYNTHETIC DEMO DATA ACTIVE" in w.value for w in app.warning)
    assert any("ephemeral cloud container" in c.value for c in app.sidebar.caption)


def test_monitoring_page_renders_with_maintenance_markers(
    monkeypatch, tmp_path: Path
) -> None:
    """Regression test: Plotly maintenance markers render without Timestamp TypeError."""
    db_url = f"sqlite:///{(tmp_path / 'maint_marker.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)
    monitoring_service.add_maintenance_event(
        machine_id="M-101",
        event_date=datetime(2026, 12, 1, 18, 0, tzinfo=UTC),
        action="Coolant strainer inspection",
        downtime_minutes=20.0,
        database_url=db_url,
    )
    mon_page = str(BASE_DIR / "dashboard" / "pages" / "monitoring.py")
    app_mon = AppTest.from_file(mon_page, default_timeout=15).run()
    assert not app_mon.exception
    assert any("SYNTHETIC DEMO DATA ACTIVE" in w.value for w in app_mon.warning)
