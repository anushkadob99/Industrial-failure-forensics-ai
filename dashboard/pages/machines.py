"""Module B: Machine Registry CRUD & Interactive Machine Health Details Page."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui import (
    INDUSTRIAL_CHART_COLORS,
    apply_industrial_chart_style,
    render_app_header,
    render_empty_state,
    render_error_state,
    render_freshness_badge,
    render_kpi_card,
    render_section_heading,
    render_status_badges_bar,
    render_synthetic_data_banner,
)
from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS
from src.data.synthetic_generator import default_sensor_config
from src.services import monitoring_service
from src.services.monitoring_service import MonitoringServiceError


def build_machine_history_chart(
    readings_df: pd.DataFrame,
    *,
    machine_id: str,
    sensors: list[str],
) -> go.Figure:
    """Create a multi-trace normalized or raw trend figure for Machine Health Details."""
    fig = go.Figure()
    for idx, sensor in enumerate(sensors):
        if sensor not in readings_df.columns or readings_df[sensor].isna().all():
            continue
        spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
        fig.add_trace(
            go.Scatter(
                x=readings_df["timestamp"],
                y=readings_df[sensor],
                mode="lines",
                name=f"{sensor} ({spec.unit})",
                line={"color": INDUSTRIAL_CHART_COLORS[idx % len(INDUSTRIAL_CHART_COLORS)], "width": 2},
            )
        )
    apply_industrial_chart_style(
        fig,
        title=f"{machine_id} — Historical Sensor Trends",
        height=330,
        xaxis_title="Timestamp (UTC)",
        yaxis_title="Measured Value",
    )
    return fig


def _render_machine_health_details_tab(machines: list[dict[str, Any]]) -> None:
    """Render Machine Health Details: status, latest sensor cards, trends, and history."""
    if not machines:
        render_empty_state(
            "No machines registered yet.",
            suggestion="Register a machine on the Register New Machine tab or load synthetic demo data on Fleet Overview.",
        )
        return

    machine_ids = [m["machine_id"] for m in machines]
    default_idx = 0
    saved_machine = st.session_state.get("selected_machine")
    if saved_machine in machine_ids:
        default_idx = machine_ids.index(saved_machine)

    selected_id = st.selectbox(
        "Inspect Machine Health",
        machine_ids,
        index=default_idx,
        key="machine_health_selector",
    )
    st.session_state["selected_machine"] = selected_id

    try:
        detail = monitoring_service.get_machine_health_detail(selected_id)
    except MonitoringServiceError as exc:
        render_error_state(str(exc))
        return

    mach = detail["machine"]
    health = detail["health"]
    quality = detail["quality_report"]

    render_status_badges_bar(
        health_status=health["health_status"],
        freshness_status=detail["freshness_status"],
        contains_synthetic=detail["contains_synthetic_data"],
    )
    render_synthetic_data_banner(detail["contains_synthetic_data"])

    if health["health_status"] == "Critical":
        st.error(f"**Health Reason ({mach['machine_id']}):** {health['reason']}")
    elif health["health_status"] == "Warning":
        st.warning(f"**Health Reason ({mach['machine_id']}):** {health['reason']}")
    else:
        st.info(f"**Health Reason ({mach['machine_id']}):** {health['reason']}")

    id1, id2, id3, id4 = st.columns(4)
    with id1:
        render_kpi_card("Machine Health", health["health_status"], tone=health["health_status"])
    with id2:
        render_kpi_card(
            "Machine Type",
            mach["machine_type"],
            delta=f"Location: {mach['location'] or '-'}",
            tone="neutral",
        )
    with id3:
        latest_ts = detail["latest_timestamp"]
        render_kpi_card(
            "Latest Reading",
            latest_ts.strftime("%Y-%m-%d %H:%M UTC") if latest_ts else "None",
            delta=render_freshness_badge(detail["freshness_status"]),
            tone=detail["freshness_status"].lower(),
        )
    with id4:
        render_kpi_card(
            "Stored Readings",
            detail["reading_count"],
            delta=f"Missingness: {quality['missingness_pct']:.1f}% | Gaps: {quality['time_gap_count']}",
            tone="warning" if quality["time_gap_count"] > 0 else "neutral",
        )

    render_section_heading(
        "Latest Sensor Readings & Illustrative Thresholds",
        "Displays latest timestamp values alongside machine-specific warn_low / warn_high limits",
    )
    if detail["reading_count"] == 0:
        render_empty_state(
            f"No sensor readings available yet for `{selected_id}`.",
            suggestion="Upload CSV sensor data or seed demo data to populate live channel cards.",
        )
    else:
        ch_cols = st.columns(3)
        for idx, ch in enumerate(detail["channel_statuses"]):
            val_display = f"{ch['value']} {ch['unit']}" if ch["value"] is not None else "Missing"
            low_txt = "-" if ch["warn_low"] is None else f"{ch['warn_low']:g}"
            high_txt = "-" if ch["warn_high"] is None else f"{ch['warn_high']:g}"
            bounds_txt = f"Bounds: [{low_txt}, {high_txt}] {ch['unit']}"
            if ch["status"] == "warning":
                tone = "warning"
                bounds_txt = f"BREACH ({ch['breach_bound']}) | {bounds_txt}"
            elif ch["status"] == "normal":
                tone = "healthy"
            else:
                tone = "neutral"
            with ch_cols[idx % 3]:
                render_kpi_card(
                    ch["sensor"].title(),
                    val_display,
                    delta=bounds_txt,
                    tone=tone,
                )

        readings_df = detail["readings_df"]
        available = [
            s for s in SENSOR_COLUMNS if s in readings_df.columns and readings_df[s].notna().any()
        ]
        if available:
            render_section_heading(
                "Historical Sensor Trends",
                "Select one or more populated channels for this machine",
            )
            chosen_sensors = st.multiselect(
                "Trend Channels",
                options=available,
                default=available[:2],
                key=f"health_trend_{selected_id}",
            )
            if chosen_sensors:
                fig_hist = build_machine_history_chart(
                    readings_df, machine_id=selected_id, sensors=chosen_sensors
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            else:
                render_empty_state("Select at least one sensor channel above to plot historical trends.")

    render_section_heading(
        "Machine History — Anomalies, Investigations & Maintenance",
        "Persisted model flags remain statistical predictions until reviewed",
    )
    h1, h2 = st.columns(2)
    with h1:
        st.markdown("**Recent Flagged Anomalies**")
        if detail["anomalies"]:
            anom_tbl = pd.DataFrame(
                [
                    {
                        "id": a["id"],
                        "timestamp": a["timestamp"].strftime("%Y-%m-%d %H:%M UTC"),
                        "score": a["anomaly_score"],
                        "status": a["review_status"],
                    }
                    for a in detail["anomalies"][:10]
                ]
            )
            st.table(anom_tbl)
        else:
            render_empty_state("No flagged anomalies recorded for this machine.")

    with h2:
        st.markdown("**Investigation History**")
        if detail["investigations"]:
            inv_tbl = pd.DataFrame(
                [
                    {
                        "id": inv["id"],
                        "title": inv["title"],
                        "status": inv["status"],
                        "start": inv["incident_start"].strftime("%Y-%m-%d %H:%M UTC"),
                    }
                    for inv in detail["investigations"]
                ]
            )
            st.table(inv_tbl)
        else:
            render_empty_state("No investigation cases linked to this machine yet.")

    st.markdown("**Maintenance History**")
    if detail["maintenance_records"]:
        maint_tbl = pd.DataFrame(
            [
                {
                    "event_date": m["event_date"].strftime("%Y-%m-%d %H:%M UTC"),
                    "action": m["action"],
                    "downtime_min": m["downtime_minutes"],
                    "notes": m["notes"] or "-",
                }
                for m in detail["maintenance_records"][:10]
            ]
        )
        st.table(maint_tbl)
    else:
        render_empty_state("No maintenance events recorded for this machine yet.")


def render_machines_page() -> None:
    """Render Machine Registry listing, Machine Health Details, creation, and archiving."""
    render_app_header(
        "Machine Registry",
        "Inspect machine health details, register assets, and configure illustrative sensor thresholds",
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=False)
    except MonitoringServiceError as exc:
        render_error_state(str(exc))
        return

    st.subheader("Registered Machines")
    if machines:
        table_df = pd.DataFrame(
            [
                {
                    "machine_id": m["machine_id"],
                    "name": m["name"],
                    "machine_type": m["machine_type"],
                    "location": m["location"] or "-",
                    "status": "Enabled" if m["enabled"] else "Archived",
                    "installation_date": m["installation_date"] or "-",
                }
                for m in machines
            ]
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)
    else:
        st.info("No machines registered yet. Add a machine below or load demo data.")

    st.divider()
    tab_health, tab_create, tab_edit = st.tabs(
        ["Machine Health Details", "Register New Machine", "Edit / Archive Machine"]
    )

    with tab_health:
        _render_machine_health_details_tab(machines)

    with tab_create, st.form("register_machine_form"):
        c1, c2 = st.columns(2)
        new_id = c1.text_input("Machine ID *", placeholder="e.g., M-105")
        new_name = c2.text_input("Machine Name *", placeholder="e.g., Cooling Fan 2")
        c3, c4 = st.columns(2)
        new_type = c3.text_input("Machine Type *", placeholder="e.g., Centrifugal Fan")
        new_loc = c4.text_input("Location / Line", placeholder="e.g., Line A")
        install_dt = st.date_input("Installation Date", value=date(2026, 1, 15))
        new_notes = st.text_area("Notes", placeholder="Optional machine notes")
        st.caption(
            "Illustrative warning thresholds below are customizable defaults "
            "(not universal industrial standards)."
        )
        cfg: dict[str, Any] = default_sensor_config()
        t_cols = st.columns(3)
        for idx, sensor in enumerate(SENSOR_COLUMNS):
            spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
            default_warn = spec.warn_high if spec.warn_high is not None else 0.0
            val = t_cols[idx % 3].number_input(
                f"{sensor.title()} warn_high ({spec.unit})",
                value=float(default_warn),
                key=f"new_warn_{sensor}",
            )
            cfg[sensor]["warn_high"] = float(val)

        submitted = st.form_submit_button("Register Machine", type="primary")
        if submitted:
            try:
                created = monitoring_service.register_machine(
                    machine_id=new_id,
                    name=new_name,
                    machine_type=new_type,
                    location=new_loc,
                    installation_date=install_dt,
                    sensor_config_json=cfg,
                    notes=new_notes,
                )
                st.success(f"Registered `{created['machine_id']}` ({created['name']}).")
                st.rerun()
            except MonitoringServiceError as exc:
                render_error_state(str(exc))

    with tab_edit:
        if not machines:
            st.caption("Register a machine first to edit or archive it.")
            return
        machine_map = {m["machine_id"]: m for m in machines}
        selected_id = st.selectbox(
            "Select Machine to Edit", list(machine_map.keys()), key="edit_machine_sel"
        )
        current = machine_map[selected_id]
        with st.form("edit_machine_form"):
            ec1, ec2 = st.columns(2)
            edit_name = ec1.text_input("Machine Name *", value=current["name"])
            edit_type = ec2.text_input("Machine Type *", value=current["machine_type"])
            ec3, ec4 = st.columns(2)
            edit_loc = ec3.text_input("Location / Line", value=current["location"])
            edit_enabled = ec4.checkbox("Enabled (uncheck to archive)", value=current["enabled"])
            edit_notes = st.text_area("Notes", value=current["notes"])

            edit_cfg = dict(current["sensor_config"])
            et_cols = st.columns(3)
            for idx, sensor in enumerate(SENSOR_COLUMNS):
                spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
                cur_entry = dict(edit_cfg.get(sensor, {}))
                cur_warn = cur_entry.get("warn_high")
                val = et_cols[idx % 3].number_input(
                    f"{sensor.title()} warn_high ({spec.unit})",
                    value=float(cur_warn if cur_warn is not None else 0.0),
                    key=f"edit_warn_{selected_id}_{sensor}",
                )
                cur_entry["warn_high"] = float(val)
                edit_cfg[sensor] = cur_entry

            if st.form_submit_button("Save Machine Changes", type="primary"):
                try:
                    updated = monitoring_service.update_registered_machine(
                        selected_id,
                        name=edit_name,
                        machine_type=edit_type,
                        location=edit_loc,
                        sensor_config_json=edit_cfg,
                        notes=edit_notes,
                        enabled=edit_enabled,
                    )
                    status_lbl = "Enabled" if updated["enabled"] else "Archived"
                    st.success(f"Updated `{updated['machine_id']}` ({status_lbl}).")
                    st.rerun()
                except MonitoringServiceError as exc:
                    render_error_state(str(exc))


if __name__ == "__main__":
    render_machines_page()
