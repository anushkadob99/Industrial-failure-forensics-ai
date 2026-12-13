"""Phase 4 tests for Fleet Overview, Interactive Sensor Monitoring, and Machine Health Details."""

from __future__ import annotations

import io
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.pages.monitoring import (
    build_sensor_monitoring_figure,
    resolve_monitoring_window,
)
from dashboard.pages.overview import build_fleet_health_distribution_figure
from src.config import BASE_DIR
from src.services import (
    anomaly_service,
    csv_import_service,
    investigation_service,
    monitoring_service,
)

APP_PATH = str(BASE_DIR / "dashboard" / "app.py")
OVERVIEW_PATH = str(BASE_DIR / "dashboard" / "pages" / "overview.py")
MONITORING_PATH = str(BASE_DIR / "dashboard" / "pages" / "monitoring.py")
MACHINES_PATH = str(BASE_DIR / "dashboard" / "pages" / "machines.py")


def test_overview_renders_empty_and_seeded_with_matching_kpis(
    monkeypatch, tmp_path: Path
) -> None:
    """Fleet Overview handles empty DB and matches service KPIs on seeded DB + events."""
    db_url = f"sqlite:///{(tmp_path / 'p4_overview.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    at_empty = AppTest.from_file(OVERVIEW_PATH, default_timeout=15).run()
    assert not at_empty.exception
    assert any("No machine sensor data" in i.value for i in at_empty.info)

    monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)
    anomaly_service.detect_machine_anomalies(
        "M-101", database_url=db_url, models_dir=tmp_path / "models"
    )
    t0 = datetime(2026, 12, 2, 14, 0, tzinfo=UTC)
    investigation_service.create_case(
        machine_id="M-101",
        title="Phase 4 Overview Test Case",
        incident_start=t0,
        incident_end=t0 + timedelta(hours=1),
        database_url=db_url,
    )
    monitoring_service.add_maintenance_event(
        machine_id="M-102",
        event_date=t0 + timedelta(hours=2),
        action="Brush check",
        downtime_minutes=10.0,
        database_url=db_url,
    )

    overview = monitoring_service.get_fleet_overview(database_url=db_url)
    at_seeded = AppTest.from_file(OVERVIEW_PATH, default_timeout=15).run()
    assert not at_seeded.exception
    assert at_seeded.session_state["selected_machine"] == "M-101"

    md_text = "\n".join(m.value for m in at_seeded.markdown)
    assert f">{overview['total_machines']}<" in md_text
    assert f">{overview['healthy_machines']}<" in md_text
    assert f">{overview['warning_machines']}<" in md_text
    assert f">{overview['critical_machines']}<" in md_text
    assert f">{overview['unreviewed_anomalies']}<" in md_text
    assert f">{overview['active_investigations']}<" in md_text
    assert len(at_seeded.dataframe) == 1
    assert len(at_seeded.dataframe[0].value) == 4
    assert len(at_seeded.table) == 1
    table_cells = [str(v) for v in at_seeded.table[0].value.to_numpy().ravel()]
    assert any("Phase 4 Overview Test Case" in v for v in table_cells)
    assert any("Brush check" in v for v in table_cells)
    assert any("Isolation Forest" in v for v in table_cells)


def test_fleet_health_distribution_figure_uses_service_counts() -> None:
    """Donut chart builder plots exact counts and labels from fleet overview data."""
    fig = build_fleet_health_distribution_figure(
        {
            "healthy_machines": 2,
            "warning_machines": 1,
            "critical_machines": 1,
            "no_data_machines": 0,
        }
    )
    pie = fig.data[0]
    assert list(pie.labels) == ["Healthy", "Warning", "Critical", "No Data"]
    assert list(pie.values) == [2, 1, 1, 0]


def test_overview_machine_selection_and_navigation_routes(
    monkeypatch, tmp_path: Path
) -> None:
    """Selecting a machine and clicking Open Sensor Monitoring switches pages with state."""
    db_url = f"sqlite:///{(tmp_path / 'p4_nav.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)

    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    at.selectbox(key="overview_machine_select").set_value("M-102").run()
    assert at.session_state["selected_machine"] == "M-102"

    btn_mon = next(b for b in at.button if b.label == "Open Sensor Monitoring")
    btn_mon.click().run()
    assert not at.exception
    assert any("Sensor Monitoring" in t.value for t in at.title)
    assert at.session_state["selected_machine"] == "M-102"


def test_monitoring_window_resolution_and_invalid_dates() -> None:
    """Quick presets and custom date validation produce exact UTC ranges or raise."""
    base = pd.DataFrame(
        {
            "timestamp": [
                datetime(2026, 12, 1, 0, 0, tzinfo=UTC),
                datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
            ]
        }
    )
    s6, e6 = resolve_monitoring_window(base, "Last 6 Hours")
    assert e6 - s6 == timedelta(hours=6)

    s24, e24 = resolve_monitoring_window(base, "Last 24 Hours")
    assert e24 - s24 == timedelta(hours=24)

    with pytest.raises(ValueError, match="End Date must be on or after Start Date"):
        resolve_monitoring_window(
            base,
            "Custom Date Range",
            custom_start_date=date(2026, 12, 5),
            custom_end_date=date(2026, 12, 4),
        )


def test_build_sensor_monitoring_figure_thresholds_anomalies_and_maintenance() -> None:
    """Plotly monitoring chart includes configured thresholds, anomaly markers, and maintenance."""
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    df = pd.DataFrame(
        {
            "timestamp": [t0, t0 + timedelta(minutes=10), t0 + timedelta(minutes=20)],
            "voltage": [230.0, 201.0, 258.0],
        }
    )
    anomalies_df = pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(minutes=10)],
            "anomaly_score": [-0.08],
            "review_status": ["unreviewed"],
        }
    )
    maint_df = pd.DataFrame(
        {
            "event_date": [t0 + timedelta(minutes=20)],
            "action": ["AVR calibration"],
            "downtime_minutes": [15.0],
        }
    )
    fig = build_sensor_monitoring_figure(
        df,
        machine_id="M-103",
        sensor="voltage",
        sensor_cfg={"voltage": {"unit": "V", "warn_low": 205.0, "warn_high": 250.0}},
        anomalies_df=anomalies_df,
        maint_df=maint_df,
    )
    trace_names = [tr.name for tr in fig.data]
    assert "voltage (V)" in trace_names
    assert "Flagged Anomaly" in trace_names
    ann_texts = [a.text for a in fig.layout.annotations]
    assert any("205" in t for t in ann_texts)
    assert any("250" in t for t in ann_texts)
    assert "AVR calibration" in ann_texts
    assert len(fig.layout.xaxis.rangeselector.buttons) == 3


def test_monitoring_page_filters_invalid_dates_and_missing_sensor_columns(
    monkeypatch, tmp_path: Path
) -> None:
    """Sensor Monitoring handles sensor filters, date validation, and missing sensor columns."""
    db_url = f"sqlite:///{(tmp_path / 'p4_mon.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    # Sparse CSV with only temperature & voltage populated (missing vibration, current, rpm, load)
    sparse_df = pd.DataFrame(
        {
            "timestamp": [
                "2026-12-01T10:00:00Z",
                "2026-12-01T18:00:00Z",
                "2026-12-02T10:00:00Z",
            ],
            "machine_id": ["M-SPARSE", "M-SPARSE", "M-SPARSE"],
            "temperature": [64.0, 68.0, 91.0],
            "voltage": [229.0, 231.0, 228.0],
        }
    )
    buf = io.BytesIO()
    sparse_df.to_csv(buf, index=False)
    csv_import_service.confirm_csv_import(
        buf.getvalue(),
        filename="sparse_test.csv",
        register_missing_machines=True,
        source_label="upload",
        database_url=db_url,
    )

    at = AppTest.from_file(MONITORING_PATH, default_timeout=15).run()
    assert not at.exception
    assert at.multiselect[0].options == ["temperature", "voltage"]

    # Switch to Last 6 Hours preset cleanly
    at.radio(key="mon_time_preset").set_value("Last 6 Hours").run()
    assert not at.exception

    # Switch to Custom Date Range with invalid end < start
    at.radio(key="mon_time_preset").set_value("Custom Date Range").run()
    at.date_input[0].set_value(date(2026, 12, 2)).run()
    at.date_input[1].set_value(date(2026, 12, 1)).run()
    assert not at.exception
    assert any("End Date must be on or after Start Date" in e.value for e in at.error)

    # Empty sensor selection shows clean empty state
    at.radio(key="mon_time_preset").set_value("All Available Data").run()
    at.multiselect(key="mon_sensors_M-SPARSE").set_value([]).run()
    assert not at.exception
    assert any("No sensor readings or channels match" in i.value for i in at.info)


def test_machine_health_details_and_preserved_crud(
    monkeypatch, tmp_path: Path
) -> None:
    """Machine Health Details shows readings, missing-data state, and keeps CRUD working."""
    db_url = f"sqlite:///{(tmp_path / 'p4_machines.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monitoring_service.seed_synthetic_demo_dataset(database_url=db_url)
    monitoring_service.register_machine(
        machine_id="M-IDLE",
        name="Idle Auxiliary Unit",
        machine_type="Standby",
        database_url=db_url,
    )
    t0 = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)
    investigation_service.create_case(
        machine_id="M-101",
        title="Health Detail Linked Case",
        incident_start=t0,
        incident_end=t0 + timedelta(hours=1),
        database_url=db_url,
    )

    at = AppTest.from_file(MACHINES_PATH, default_timeout=15).run()
    assert not at.exception
    assert len(at.dataframe) == 1
    md_m101 = "\n".join(m.value for m in at.markdown)
    assert "Temperature" in md_m101
    assert any("Health Detail Linked Case" in str(v) for t in at.table for v in t.value.to_numpy().ravel())

    # Switch Machine Health selector to M-IDLE with zero readings
    at.selectbox(key="machine_health_selector").set_value("M-IDLE").run()
    assert not at.exception
    assert any("No sensor readings available yet for `M-IDLE`" in i.value for i in at.info)

    # Verify Register New Machine form still works end-to-end
    at.text_input[0].set_value("M-999")
    at.text_input[1].set_value("Verification Fan")
    at.text_input[2].set_value("Axial Fan")
    at.button[0].click().run()
    assert not at.exception
    registered = monitoring_service.list_registered_machines(database_url=db_url)
    assert any(m["machine_id"] == "M-999" for m in registered)
