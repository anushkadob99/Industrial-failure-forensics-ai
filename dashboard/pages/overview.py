"""Module A: Fleet Overview Streamlit page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.ui import (
    render_app_header,
    render_freshness_badge,
    render_synthetic_data_banner,
)
from src.config import ILLUSTRATIVE_SENSOR_RANGES
from src.services import monitoring_service
from src.services.monitoring_service import MonitoringServiceError


def render_overview_page() -> None:
    """Render the Fleet Overview dashboard using service-layer data only."""
    render_app_header(
        "Fleet Overview",
        "Post-event industrial machine monitoring & investigation readiness",
    )

    try:
        overview = monitoring_service.get_fleet_overview()
    except MonitoringServiceError as exc:
        st.error(f"Unable to load fleet overview from database: {exc}")
        return

    render_synthetic_data_banner(overview["contains_synthetic_data"])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Registered Machines", overview["total_machines"])
    col2.metric("Machines With Readings", overview["machines_with_readings"])
    col3.metric("Active Investigations", overview["active_investigations"])
    col4.metric("Recent Anomalies", overview["recent_anomalies"])

    freshness_label = render_freshness_badge(overview["freshness_status"])
    latest_ts = overview["latest_reading_ts"]
    ts_text = latest_ts.strftime("%Y-%m-%d %H:%M:%S UTC") if latest_ts else "None"

    meta1, meta2 = st.columns(2)
    meta1.metric("Dataset Freshness", freshness_label)
    meta2.metric("Latest Reading Timestamp", ts_text)

    if overview["latest_import"] is not None:
        imp = overview["latest_import"]
        st.caption(
            f"Latest import: `{imp['filename']}` | Source: `{imp['source_label']}` | "
            f"Accepted rows: `{imp['accepted_rows']}`"
        )

    if overview["total_machines"] == 0 or overview["machines_with_readings"] == 0:
        st.info(
            "No machine sensor data is currently stored in the local database. "
            "You can load the labeled synthetic demo dataset below to inspect "
            "the fleet workflow."
        )
        if st.button("Load Labeled Synthetic Demo Dataset", type="primary"):
            try:
                result = monitoring_service.seed_synthetic_demo_dataset()
                st.success(
                    f"Loaded {result['machines_created']} machines and "
                    f"{result['readings_inserted']} synthetic readings."
                )
                st.rerun()
            except MonitoringServiceError as exc:
                st.error(f"Failed to seed demo dataset: {exc}")
        return

    st.subheader("Registered Machine Fleet")
    fleet_df = pd.DataFrame(overview["machine_rows"])
    st.dataframe(fleet_df, use_container_width=True, hide_index=True)

    st.subheader("Recent Sensor Summary")
    machine_ids = [row["machine_id"] for row in overview["machine_rows"]]
    selected_machine = st.selectbox("Select Machine", machine_ids)
    sensor_choices = list(ILLUSTRATIVE_SENSOR_RANGES.keys())
    selected_sensor = st.selectbox("Select Sensor Channel", sensor_choices)

    readings_df = monitoring_service.get_recent_sensor_summary(selected_machine)
    if readings_df.empty or selected_sensor not in readings_df.columns:
        st.info(f"No sensor readings available for `{selected_machine}`.")
        return

    unit = ILLUSTRATIVE_SENSOR_RANGES[selected_sensor].unit
    fig = px.line(
        readings_df,
        x="timestamp",
        y=selected_sensor,
        title=f"{selected_machine} — {selected_sensor.title()} ({unit})",
        labels={"timestamp": "Timestamp (UTC)", selected_sensor: f"{selected_sensor} ({unit})"},
    )
    st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    render_overview_page()
