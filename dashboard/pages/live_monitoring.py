"""Phase 3: Live Sensor Monitoring, IoT Simulation, and Optional MQTT Dashboard Page."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui import (
    INDUSTRIAL_CHART_COLORS,
    apply_industrial_chart_style,
    format_status_badge_html,
    render_app_header,
    render_empty_state,
    render_error_state,
    render_kpi_card,
    render_section_heading,
)
from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS
from src.data.live_simulator import (
    SIMULATION_FAULT_PROFILES,
    LiveTelemetrySimulator,
)
from src.data.mqtt_client import MqttTelemetryBridge, load_mqtt_config
from src.services import live_monitoring_service, monitoring_service
from src.services.live_monitoring_service import LiveMonitoringServiceError
from src.services.monitoring_service import MonitoringServiceError


def _get_simulator() -> LiveTelemetrySimulator:
    """Retrieve or initialize session-local deterministic simulator."""
    if "phase3_live_simulator" not in st.session_state:
        st.session_state["phase3_live_simulator"] = LiveTelemetrySimulator()
    return st.session_state["phase3_live_simulator"]


def _build_live_chart(
    df: pd.DataFrame,
    *,
    channels: list[str],
    sensor_config: dict[str, Any],
    alerts: list[dict[str, Any]],
) -> go.Figure:
    """Build multi-channel Plotly live telemetry trace with threshold lines."""
    fig = go.Figure()
    if df.empty or not channels:
        apply_industrial_chart_style(
            fig,
            title="Live Simulated Sensor Stream",
            height=350,
            xaxis_title="Timestamp (UTC)",
            yaxis_title="Sensor Value",
        )
        return fig

    for idx, ch in enumerate(channels):
        if ch not in df.columns:
            continue
        series = pd.to_numeric(df[ch], errors="coerce")
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=series,
                mode="lines+markers",
                name=ch,
                line={"width": 2, "color": INDUSTRIAL_CHART_COLORS[idx % len(INDUSTRIAL_CHART_COLORS)]},
                marker={"size": 5},
            )
        )
        if len(channels) == 1:
            spec = ILLUSTRATIVE_SENSOR_RANGES[ch]
            entry = sensor_config.get(ch, {}) if isinstance(sensor_config.get(ch), dict) else {}
            w_high = entry.get("warn_high", spec.warn_high)
            w_low = entry.get("warn_low", spec.warn_low)
            if w_high is not None:
                fig.add_hline(
                    y=float(w_high),
                    line_dash="dash",
                    line_color="#B91C1C",
                    annotation_text=f"warn_high ({w_high})",
                )
            if w_low is not None:
                fig.add_hline(
                    y=float(w_low),
                    line_dash="dot",
                    line_color="#B45309",
                    annotation_text=f"warn_low ({w_low})",
                )

    if alerts:
        flagged = df[df["quality_flag"] == "flagged"]
        if not flagged.empty and channels[0] in flagged.columns:
            fig.add_trace(
                go.Scatter(
                    x=flagged["timestamp"],
                    y=pd.to_numeric(flagged[channels[0]], errors="coerce"),
                    mode="markers",
                    name="Threshold Breach / Alert",
                    marker={"size": 10, "color": "#DC2626", "symbol": "diamond"},
                )
            )

    apply_industrial_chart_style(
        fig,
        title="Simulated Live Telemetry Stream (Real-Time Buffer + DB Persistence)",
        height=360,
        xaxis_title="Event Timestamp (UTC)",
        yaxis_title="Engineering Value",
        hovermode="x unified",
    )
    return fig


def _render_live_stream_panel(
    *,
    machine_id: str,
    operating_mode: str,
    fault_profile: str,
    fault_severity: float,
    selected_channels: list[str],
    persist_to_db: bool,
    step_once: bool,
) -> None:
    """Render live KPI cards, charts, alerts, recommendations, and telemetry history."""
    sim = _get_simulator()
    if st.session_state.get("live_sim_running", False) or step_once:
        try:
            res = live_monitoring_service.step_and_ingest_live_tick(
                sim,
                machine_id,
                operating_mode=operating_mode,
                fault_profile=fault_profile,
                fault_severity=fault_severity,
                persist_to_db=persist_to_db,
            )
            st.session_state["phase3_last_tick"] = res["tick"]
            if not persist_to_db:
                buf = st.session_state.setdefault("phase3_memory_buffer", [])
                buf.append(res["tick"])
                st.session_state["phase3_memory_buffer"] = buf[-60:]
        except LiveMonitoringServiceError as exc:
            render_error_state(str(exc), title="Live Tick Failed")
            return

    try:
        snapshot = live_monitoring_service.get_live_machine_snapshot(machine_id, limit=60)
    except LiveMonitoringServiceError as exc:
        render_error_state(str(exc), title="Snapshot Unavailable")
        return

    df = snapshot["readings_df"]
    if not persist_to_db and st.session_state.get("phase3_memory_buffer"):
        mem_rows = [
            r for r in st.session_state["phase3_memory_buffer"] if r["machine_id"] == machine_id
        ]
        if mem_rows:
            mem_df = pd.DataFrame(mem_rows)
            mem_df["quality_flag"] = mem_df["breach_count"].apply(
                lambda c: "flagged" if c and int(c) > 0 else "ok"
            )
            df = mem_df

    latest = df.iloc[-1].to_dict() if not df.empty else None
    health = snapshot["health_status"]
    badges = (
        format_status_badge_html(health, prefix="Health")
        + format_status_badge_html("synthetic", prefix="Mode")
        + (
            format_status_badge_html("live", prefix="Stream")
            if st.session_state.get("live_sim_running")
            else format_status_badge_html("recent", prefix="Stream")
        )
    )
    st.markdown(
        badges + " `source_label='simulated_live'` (software simulation; not real plant PLC hardware)",
        unsafe_allow_html=True,
    )

    if latest is None:
        render_empty_state(
            f"No live or historical telemetry stored yet for `{machine_id}`.",
            title="Waiting for Telemetry",
            suggestion="Click 'Start Simulation' or 'Step +1 Reading' to generate simulated IoT readings.",
        )
        return

    ts_val = pd.to_datetime(latest["timestamp"], utc=True).strftime("%Y-%m-%d %H:%M:%S UTC")
    st.caption(f"Latest Event Timestamp: **{ts_val}** | Machine: **{snapshot['machine_name']}**")

    kpi_cols = st.columns(len(SENSOR_COLUMNS))
    for col, sensor in zip(kpi_cols, SENSOR_COLUMNS, strict=True):
        spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
        entry = snapshot["sensor_config"].get(sensor, {}) if isinstance(snapshot["sensor_config"], dict) else {}
        unit = str(entry.get("unit") or spec.unit)
        val = latest.get(sensor)
        w_high = entry.get("warn_high", spec.warn_high)
        w_low = entry.get("warn_low", spec.warn_low)
        breached = False
        if val is not None:
            if w_high is not None and float(val) > float(w_high):
                breached = True
            if w_low is not None and float(val) < float(w_low):
                breached = True
        with col:
            render_kpi_card(
                f"{sensor.upper()} ({unit})",
                f"{val:.2f}" if val is not None else "N/A",
                tone="critical" if breached else "healthy",
            )

    st.plotly_chart(
        _build_live_chart(
            df,
            channels=selected_channels,
            sensor_config=snapshot["sensor_config"],
            alerts=snapshot["alerts"],
        ),
        use_container_width=True,
    )

    a_col, r_col = st.columns(2)
    with a_col:
        render_section_heading(
            "Active Unreviewed Alerts (Deduplicated)",
            "Continuing threshold streaks inside the cooldown window are deduplicated automatically.",
        )
        alerts = snapshot["alerts"]
        if alerts:
            st.dataframe(pd.DataFrame(alerts), use_container_width=True, hide_index=True)
            if st.button("Open Investigation Case from Latest Alert", type="primary"):
                try:
                    top_alert = alerts[0]
                    esc = live_monitoring_service.open_investigation_from_live_alert(
                        machine_id,
                        alert_summary=f"Alert #{top_alert['id']} ({top_alert['timestamp']}): {top_alert['notes']}",
                    )
                    st.success(
                        f"Opened Investigation Case #{esc['case']['id']} for `{machine_id}` "
                        f"({esc['evidence_extracted']} evidence item(s) attached & recommendations linked)."
                    )
                except LiveMonitoringServiceError as exc:
                    render_error_state(str(exc), title="Alert Escalation Failed")
        else:
            render_empty_state(
                f"No unreviewed live abnormality alerts for `{machine_id}`.",
                title="Nominal Operating Stream",
            )

    with r_col:
        render_section_heading(
            "Linked Maintenance Recommendations",
            "Synchronized automatically from Phase 2 rule-based engine when abnormal readings occur.",
        )
        recs = snapshot["recommendations"]
        if recs:
            rec_df = pd.DataFrame(
                [
                    {
                        "id": r["id"],
                        "priority": r["priority"],
                        "symptom": r["detected_symptom"],
                        "status": r["confirmation_status"],
                        "action": r["suggested_action"],
                    }
                    for r in recs[:6]
                ]
            )
            st.dataframe(rec_df, use_container_width=True, hide_index=True)
        else:
            render_empty_state(
                f"No pending recommendations for `{machine_id}`.",
                title="No Advisory Actions Pending",
            )

    with st.expander("Recent Telemetry Buffer", expanded=False):
        show_cols = ["timestamp", "device_channel", *SENSOR_COLUMNS, "quality_flag"]
        existing_cols = [c for c in show_cols if c in df.columns]
        st.dataframe(
            df[existing_cols].tail(25).iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )


def render_live_monitoring_page() -> None:
    """Render Live IoT Monitoring, simulation controls, thresholds, and optional MQTT panel."""
    render_app_header(
        "Live Monitoring & IoT Simulation",
        "Continuous simulated telemetry stream (`simulated_live`) with alert deduplication and optional MQTT bridge",
    )
    st.warning(
        "**SIMULATED TELEMETRY MODE:** Unless connected to a configured industrial MQTT broker, "
        "readings on this page are software-generated simulations (`source_label='simulated_live'`) "
        "and do not come from physical sensors."
    )

    try:
        overview = monitoring_service.get_fleet_overview()
    except MonitoringServiceError as exc:
        render_error_state(str(exc), title="Fleet Load Failed")
        return

    machines = [r["machine_id"] for r in overview.get("machine_rows", [])]
    if not machines:
        render_empty_state(
            "No registered machines exist yet.",
            title="Fleet Empty",
            suggestion="Register a machine on Machine Registry or seed the synthetic demo on Fleet Overview.",
        )
        return

    render_section_heading(
        "1. Simulation & Stream Controls",
        "Hardware-free simulated telemetry stream using safe Streamlit fragments without orphan threads.",
    )
    c1, c2, c3, c4 = st.columns([1.4, 1.3, 1.5, 1.0])
    with c1:
        selected_machine = st.selectbox("Machine", options=machines)
    with c2:
        operating_mode = st.selectbox(
            "Operating Mode",
            options=["normal", "abnormal"],
            format_func=lambda m: "Normal Operating Cycle" if m == "normal" else "Fault Simulation Active",
        )
    with c3:
        fault_profile = st.selectbox(
            "Fault Simulation Profile",
            options=[p for p in SIMULATION_FAULT_PROFILES if p != "normal"]
            if operating_mode == "abnormal"
            else ["normal"],
        )
    with c4:
        refresh_sec = st.selectbox(
            "Refresh Cadence",
            options=[2, 5, 10],
            index=1,
            format_func=lambda s: f"Every {s}s",
        )

    s1, s2, s3, s4, s5 = st.columns([1.2, 1.2, 1.3, 1.4, 1.4])
    with s1:
        if st.button("Start Simulation", type="primary"):
            st.session_state["live_sim_running"] = True
    with s2:
        if st.button("Stop Simulation"):
            st.session_state["live_sim_running"] = False
    with s3:
        step_once = st.button("Step +1 Reading")
    with s4:
        fault_severity = st.slider(
            "Fault Severity",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.25,
            disabled=(operating_mode == "normal"),
        )
    with s5:
        persist_to_db = st.checkbox("Persist stream to SQLite DB", value=True)

    selected_channels = st.multiselect(
        "Displayed Live Channels",
        options=list(SENSOR_COLUMNS),
        default=["temperature", "vibration", "current"],
    )

    is_running = bool(st.session_state.get("live_sim_running", False))
    run_interval = timedelta(seconds=refresh_sec) if is_running else None

    @st.fragment(run_every=run_interval)
    def _live_fragment() -> None:
        _render_live_stream_panel(
            machine_id=selected_machine,
            operating_mode=operating_mode,
            fault_profile=fault_profile,
            fault_severity=fault_severity,
            selected_channels=selected_channels or ["temperature"],
            persist_to_db=persist_to_db,
            step_once=step_once,
        )

    _live_fragment()

    with st.expander("Sensor Threshold Configuration (Applied to Live Alerts)", expanded=False):
        try:
            snap = live_monitoring_service.get_live_machine_snapshot(selected_machine, limit=1)
            cur_cfg = snap["sensor_config"]
        except LiveMonitoringServiceError:
            cur_cfg = {}

        with st.form(key=f"live_thresh_form_{selected_machine}"):
            updates: dict[str, dict[str, float | None]] = {}
            cols = st.columns(3)
            for idx, sensor in enumerate(SENSOR_COLUMNS):
                spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
                entry = cur_cfg.get(sensor, {}) if isinstance(cur_cfg.get(sensor), dict) else {}
                cur_low = entry.get("warn_low", spec.warn_low)
                cur_high = entry.get("warn_high", spec.warn_high)
                with cols[idx % 3]:
                    st.caption(f"**{sensor}** ({spec.unit})")
                    new_low = st.number_input(
                        f"{sensor} warn_low (0=none)",
                        value=float(cur_low) if cur_low is not None else 0.0,
                        key=f"thr_low_{selected_machine}_{sensor}",
                    )
                    new_high = st.number_input(
                        f"{sensor} warn_high",
                        value=float(cur_high) if cur_high is not None else float(spec.plausible_max),
                        key=f"thr_high_{selected_machine}_{sensor}",
                    )
                    updates[sensor] = {
                        "warn_low": new_low if new_low > 0 else None,
                        "warn_high": new_high,
                    }
            if st.form_submit_button("Save Machine Thresholds"):
                try:
                    live_monitoring_service.update_machine_thresholds(
                        selected_machine, updates
                    )
                    st.success(f"Updated sensor alert thresholds for `{selected_machine}`.")
                except LiveMonitoringServiceError as exc:
                    render_error_state(str(exc), title="Threshold Update Failed")

    with st.expander("Optional MQTT Hardware Integration (`paho-mqtt`)", expanded=False):
        mqtt_cfg = load_mqtt_config()
        bridge = st.session_state.get("phase3_mqtt_bridge")
        if bridge is None:
            bridge = MqttTelemetryBridge(mqtt_cfg)
            st.session_state["phase3_mqtt_bridge"] = bridge

        status_info = bridge.snapshot_status()
        st.json(status_info)
        if not mqtt_cfg.is_configured:
            st.info(
                "MQTT broker is not configured (`MQTT_BROKER_HOST` env var or `st.secrets['mqtt']`). "
                "Operating cleanly in hardware-free software simulation mode."
            )
        else:
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                if st.button("Connect MQTT Broker"):
                    ok = bridge.connect()
                    if ok:
                        st.info("MQTT connection initiated.")
                    else:
                        render_error_state(bridge.last_error, title="MQTT Connect Failed")
            with mc2:
                if st.button("Poll & Ingest MQTT Buffer"):
                    msgs = bridge.pop_readings()
                    ingested = 0
                    for msg in msgs:
                        try:
                            live_monitoring_service.ingest_live_reading(msg)
                            ingested += 1
                        except LiveMonitoringServiceError as exc:
                            render_error_state(str(exc))
                    st.success(f"Ingested {ingested} validated MQTT hardware reading(s).")
            with mc3:
                if st.button("Disconnect MQTT Broker"):
                    bridge.disconnect()
                    st.info("MQTT disconnected cleanly.")


if __name__ == "__main__":
    render_live_monitoring_page()
