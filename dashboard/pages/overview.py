"""Module A: Interactive Fleet Overview Dashboard Page."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.errors import StreamlitAPIException

from dashboard.ui import (
    apply_industrial_chart_style,
    get_status_style,
    render_app_header,
    render_empty_state,
    render_error_state,
    render_freshness_badge,
    render_kpi_card,
    render_section_heading,
    render_status_badges_bar,
    render_synthetic_data_banner,
)
from src.config import ILLUSTRATIVE_SENSOR_RANGES
from src.services import monitoring_service
from src.services.monitoring_service import MonitoringServiceError

HEALTH_CATEGORIES: tuple[str, ...] = ("Healthy", "Warning", "Critical", "No Data")


def build_fleet_health_distribution_figure(overview: dict[str, Any]) -> go.Figure:
    """Create an interactive Plotly donut chart of machine health distribution."""
    dist = overview.get("health_distribution") or {
        "Healthy": overview.get("healthy_machines", 0),
        "Warning": overview.get("warning_machines", 0),
        "Critical": overview.get("critical_machines", 0),
        "No Data": overview.get("no_data_machines", 0),
    }
    labels = list(HEALTH_CATEGORIES)
    values = [int(dist.get(lbl, 0)) for lbl in labels]
    colors = [get_status_style(lbl)["accent"] for lbl in labels]
    total = sum(values)

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                sort=False,
                marker={"colors": colors, "line": {"color": "#FFFFFF", "width": 2}},
                textinfo="label+value" if total > 0 else "none",
                hovertemplate="%{label}: %{value} machine(s) (%{percent})<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:11px;color:#475569'>Machines</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 18, "color": "#0F172A"},
    )
    apply_industrial_chart_style(
        fig,
        title="Fleet Health Distribution",
        height=350,
        hovermode="closest",
        show_legend=True,
    )
    fig.update_layout(
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.06,
            "xanchor": "center",
            "x": 0.5,
        },
        margin={"l": 16, "r": 16, "t": 54, "b": 64},
    )
    fig.update_xaxes(showgrid=False, showticklabels=False, zeroline=False, title_text="")
    fig.update_yaxes(showgrid=False, showticklabels=False, zeroline=False, title_text="")
    return fig


def _switch_to_monitoring() -> None:
    """Navigate cleanly to the Sensor Monitoring page when inside st.navigation."""
    from dashboard.pages.monitoring import render_monitoring_page

    try:
        st.switch_page(st.Page(render_monitoring_page, title="Sensor Monitoring"))
    except StreamlitAPIException:
        st.info("Use the sidebar navigation link to open Sensor Monitoring.")


def _switch_to_machine_health() -> None:
    """Navigate cleanly to Machine Registry & Health Details page."""
    from dashboard.pages.machines import render_machines_page

    try:
        st.switch_page(st.Page(render_machines_page, title="Machine Registry"))
    except StreamlitAPIException:
        st.info("Use the sidebar navigation link to open Machine Registry.")


def render_overview_page() -> None:
    """Render the interactive Fleet Overview dashboard using service-layer data only."""
    render_app_header(
        "Fleet Overview",
        "Post-event industrial machine monitoring & investigation readiness",
    )

    try:
        overview = monitoring_service.get_fleet_overview()
    except MonitoringServiceError as exc:
        render_error_state(f"Unable to load fleet overview from database: {exc}")
        return

    render_status_badges_bar(
        freshness_status=overview["freshness_status"],
        contains_synthetic=overview["contains_synthetic_data"],
    )
    render_synthetic_data_banner(overview["contains_synthetic_data"])

    freshness_label = render_freshness_badge(overview["freshness_status"])
    latest_ts = overview["latest_reading_ts"]
    ts_text = latest_ts.strftime("%Y-%m-%d %H:%M:%S UTC") if latest_ts else "None"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Machines", overview["total_machines"], tone="neutral")
    with k2:
        render_kpi_card(
            "Healthy Machines",
            overview.get("healthy_machines", 0),
            tone="healthy" if overview.get("healthy_machines", 0) > 0 else "neutral",
        )
    with k3:
        warn_cnt = overview.get("warning_machines", 0)
        render_kpi_card(
            "Warning Machines",
            warn_cnt,
            tone="warning" if warn_cnt > 0 else "neutral",
        )
    with k4:
        crit_cnt = overview.get("critical_machines", 0)
        render_kpi_card(
            "Critical Machines",
            crit_cnt,
            tone="critical" if crit_cnt > 0 else "neutral",
        )

    m1, m2, m3, m4 = st.columns(4)
    unrev_cnt = overview.get("unreviewed_anomalies", overview["recent_anomalies"])
    with m1:
        render_kpi_card(
            "Unreviewed Anomalies",
            unrev_cnt,
            delta=f"{overview['recent_anomalies']} total flagged",
            tone="warning" if unrev_cnt > 0 else "neutral",
        )
    with m2:
        inv_cnt = overview["active_investigations"]
        render_kpi_card(
            "Active Investigations",
            inv_cnt,
            delta=f"{overview.get('recorded_incidents', 0)} total cases",
            tone="info" if inv_cnt > 0 else "neutral",
        )
    with m3:
        render_kpi_card(
            "Dataset Freshness",
            overview["freshness_status"],
            delta=freshness_label,
            tone=overview["freshness_status"].lower(),
        )
    with m4:
        render_kpi_card(
            "Latest Reading (UTC)",
            ts_text if latest_ts else "None",
            delta=f"{overview['machines_with_readings']}/{overview['total_machines']} machines active",
            tone="neutral",
        )

    if overview["latest_import"] is not None:
        imp = overview["latest_import"]
        st.caption(
            f"Latest import: `{imp['filename']}` | Source: `{imp['source_label']}` | "
            f"Accepted rows: `{imp['accepted_rows']}`"
        )

    if overview["total_machines"] == 0 or overview["machines_with_readings"] == 0:
        render_empty_state(
            "No machine sensor data is currently stored in the local database. "
            "You can load the labeled synthetic demo dataset below to inspect "
            "the fleet workflow.",
            suggestion="Load synthetic demo data below or upload a sensor CSV on CSV Upload & Preview.",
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
                render_error_state(f"Failed to seed demo dataset: {exc}")
        return

    machine_rows = overview["machine_rows"]
    machine_ids = [row["machine_id"] for row in machine_rows]
    default_idx = 0
    saved_machine = st.session_state.get("selected_machine")
    if saved_machine in machine_ids:
        default_idx = machine_ids.index(saved_machine)

    render_section_heading(
        "Fleet Health & Machine Focus",
        "Inspect health distribution and drill down to Sensor Monitoring or Machine Health Details",
    )

    sel_col, nav1_col, nav2_col = st.columns([2.2, 1.1, 1.1])
    selected_machine = sel_col.selectbox(
        "Selected Machine",
        machine_ids,
        index=default_idx,
        key="overview_machine_select",
    )
    st.session_state["selected_machine"] = selected_machine
    if nav1_col.button("Open Sensor Monitoring", use_container_width=True):
        _switch_to_monitoring()
    if nav2_col.button("Open Machine Health", use_container_width=True):
        _switch_to_machine_health()

    selected_row = next(r for r in machine_rows if r["machine_id"] == selected_machine)
    st.caption(
        f"**{selected_row['machine_id']} ({selected_row['name']})** — "
        f"Health: `{selected_row.get('health_status', 'Unknown')}` | "
        f"{selected_row.get('health_reason', '')}"
    )

    chart_col, table_col = st.columns([1.05, 1.95])
    with chart_col:
        fig_dist = build_fleet_health_distribution_figure(overview)
        st.plotly_chart(fig_dist, use_container_width=True)

    with table_col:
        st.markdown("**Registered Machine Fleet**")
        fleet_df = pd.DataFrame(
            [
                {
                    "machine_id": r["machine_id"],
                    "name": r["name"],
                    "health_status": r.get("health_status", "Unknown"),
                    "latest_timestamp": r["latest_timestamp"],
                    "unreviewed_anomalies": r.get("unreviewed_anomalies", 0),
                    "open_investigations": r.get("open_investigations", 0),
                    "reading_count": r["reading_count"],
                    "freshness": r["freshness"],
                    "status": r["status"],
                }
                for r in machine_rows
            ]
        )
        st.dataframe(fleet_df, use_container_width=True, hide_index=True)

    render_section_heading(
        "Recent Anomalies, Investigations & Maintenance Events",
        "Statistical anomaly flags are model predictions until confirmed by engineering review",
    )
    event_scope = st.radio(
        "Event Scope",
        ["All Fleet Machines", f"Selected Machine ({selected_machine})"],
        horizontal=True,
        key="overview_event_scope",
    )
    scope_machine_id = None if event_scope == "All Fleet Machines" else selected_machine
    try:
        recent_events = monitoring_service.get_recent_fleet_events(
            limit=12, machine_id=scope_machine_id
        )
    except MonitoringServiceError as exc:
        render_error_state(str(exc))
        recent_events = []

    if recent_events:
        events_df = pd.DataFrame(
            [
                {
                    "timestamp": (
                        ev["timestamp"].strftime("%Y-%m-%d %H:%M UTC")
                        if ev["timestamp"] is not None
                        else "-"
                    ),
                    "machine_id": ev["machine_id"],
                    "event_type": ev["event_type"],
                    "status": ev["status"],
                    "description": ev["summary"],
                }
                for ev in recent_events
            ]
        )
        st.table(events_df)
    else:
        render_empty_state(
            "No anomalies, investigation cases, or maintenance records recorded for this selection yet.",
            suggestion="Run Isolation Forest on Anomaly Detection or open a case on Investigations.",
        )

    render_section_heading(
        f"Recent Sensor Preview — {selected_machine}",
        "Latest 120 chronological readings for quick channel inspection",
    )
    sensor_choices = list(ILLUSTRATIVE_SENSOR_RANGES.keys())
    selected_sensor = st.selectbox(
        "Preview Sensor Channel", sensor_choices, key="overview_sensor_select"
    )
    readings_df = monitoring_service.get_recent_sensor_summary(selected_machine)
    if readings_df.empty or selected_sensor not in readings_df.columns:
        render_empty_state(f"No sensor readings available for `{selected_machine}`.")
        return

    unit = ILLUSTRATIVE_SENSOR_RANGES[selected_sensor].unit
    fig = px.line(
        readings_df,
        x="timestamp",
        y=selected_sensor,
        labels={"timestamp": "Timestamp (UTC)", selected_sensor: f"{selected_sensor} ({unit})"},
    )
    apply_industrial_chart_style(
        fig,
        title=f"{selected_machine} — {selected_sensor.title()} ({unit})",
        height=310,
        xaxis_title="Timestamp (UTC)",
        yaxis_title=f"{selected_sensor} ({unit})",
    )
    st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    render_overview_page()
