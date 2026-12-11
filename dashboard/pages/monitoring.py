"""Module E: Interactive Multi-Sensor Trend Monitoring Page."""

from __future__ import annotations

from datetime import UTC, datetime, time

import plotly.graph_objects as go
import streamlit as st

from dashboard.ui import (
    render_app_header,
    render_freshness_badge,
    render_synthetic_data_banner,
)
from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS
from src.services import monitoring_service
from src.services.monitoring_service import MonitoringServiceError


def render_monitoring_page() -> None:
    """Render machine selector, date filters, freshness badge, and Plotly trends."""
    render_app_header(
        "Sensor Monitoring",
        "Inspect temperature, vibration, voltage, current, RPM, and load trends",
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=False)
    except MonitoringServiceError as exc:
        st.error(str(exc))
        return

    if not machines:
        st.info(
            "No machines registered yet. Load demo data on Fleet Overview or "
            "register a machine in Machine Registry."
        )
        return

    machine_ids = [m["machine_id"] for m in machines]
    selected_machine = st.selectbox("Machine", machine_ids, key="mon_machine")

    try:
        full_payload = monitoring_service.get_monitoring_payload(selected_machine)
    except MonitoringServiceError as exc:
        st.error(str(exc))
        return

    render_synthetic_data_banner(full_payload["contains_synthetic_data"])

    freshness_text = render_freshness_badge(full_payload["freshness_status"])
    latest_ts = full_payload["latest_timestamp"]
    latest_str = latest_ts.strftime("%Y-%m-%d %H:%M:%S UTC") if latest_ts else "None"

    k1, k2, k3 = st.columns(3)
    k1.metric("Dataset Freshness", freshness_text)
    k2.metric("Latest Reading Timestamp", latest_str)
    k3.metric("Total Stored Readings", len(full_payload["readings_df"]))

    full_df = full_payload["readings_df"]
    if full_df.empty:
        st.info(f"No sensor readings recorded for `{selected_machine}` yet.")
        return

    min_date = full_df["timestamp"].min().date()
    max_date = full_df["timestamp"].max().date()

    f1, f2, f3 = st.columns(3)
    start_date = f1.date_input("Start Date", value=min_date, min_value=min_date, max_value=max_date)
    end_date = f2.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)
    default_sensors = [
        s for s in ("temperature", "vibration", "voltage") if s in full_payload["available_sensors"]
    ] or full_payload["available_sensors"][:2]
    selected_sensors = f3.multiselect(
        "Sensor Channels",
        options=full_payload["available_sensors"] or list(SENSOR_COLUMNS),
        default=default_sensors,
    )

    if end_date < start_date:
        st.error("End Date must be on or after Start Date.")
        return

    start_dt = datetime.combine(start_date, time.min, tzinfo=UTC)
    end_dt = datetime.combine(end_date, time.max, tzinfo=UTC)

    try:
        payload = monitoring_service.get_monitoring_payload(
            selected_machine, start_ts=start_dt, end_ts=end_dt
        )
    except MonitoringServiceError as exc:
        st.error(str(exc))
        return

    df = payload["readings_df"]
    if df.empty or not selected_sensors:
        st.info("No readings or sensor channels selected for this date range.")
        return

    sensor_cfg = payload["machine"]["sensor_config"]
    anomalies_df = payload["anomalies_df"]
    maint_df = payload["maintenance_df"]

    for sensor in selected_sensors:
        if sensor not in df.columns or df[sensor].isna().all():
            continue
        spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df[sensor],
                mode="lines",
                name=f"{sensor} ({spec.unit})",
            )
        )

        warn_high = (
            sensor_cfg.get(sensor, {}).get("warn_high")
            if isinstance(sensor_cfg.get(sensor), dict)
            else spec.warn_high
        )
        if warn_high is not None and warn_high > 0:
            fig.add_hline(
                y=float(warn_high),
                line_dash="dash",
                annotation_text=f"Illustrative warn_high ({warn_high} {spec.unit})",
            )

        if not anomalies_df.empty:
            matched = df.merge(
                anomalies_df[["timestamp", "anomaly_score"]],
                on="timestamp",
                how="inner",
            )
            if not matched.empty:
                fig.add_trace(
                    go.Scatter(
                        x=matched["timestamp"],
                        y=matched[sensor],
                        mode="markers",
                        name="Detected Anomaly",
                        marker={"size": 8, "symbol": "x"},
                    )
                )

        if not maint_df.empty:
            for _, m_row in maint_df.iterrows():
                ev_dt = m_row["event_date"]
                x_iso = ev_dt.isoformat() if hasattr(ev_dt, "isoformat") else str(ev_dt)
                fig.add_shape(
                    type="line",
                    x0=x_iso,
                    x1=x_iso,
                    y0=0,
                    y1=1,
                    yref="paper",
                    line={"dash": "dot", "width": 1.5, "color": "orange"},
                )
                fig.add_annotation(
                    x=x_iso,
                    y=1.0,
                    yref="paper",
                    text=str(m_row["action"]),
                    showarrow=False,
                    yanchor="bottom",
                    font={"size": 10, "color": "orange"},
                )

        fig.update_layout(
            title=f"{selected_machine} — {sensor.title()} ({spec.unit})",
            xaxis_title="Timestamp (UTC)",
            yaxis_title=f"{sensor} ({spec.unit})",
            height=340,
        )
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    render_monitoring_page()
