"""Module E: Interactive Multi-Sensor Trend Monitoring Page."""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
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
from src.config import ILLUSTRATIVE_SENSOR_RANGES
from src.services import monitoring_service
from src.services.monitoring_service import MonitoringServiceError

TIME_PRESETS: tuple[str, ...] = (
    "All Available Data",
    "Last 24 Hours",
    "Last 6 Hours",
    "Custom Date Range",
)


def resolve_monitoring_window(
    full_df: pd.DataFrame,
    preset: str,
    *,
    custom_start_date: Any | None = None,
    custom_end_date: Any | None = None,
) -> tuple[datetime, datetime]:
    """Compute validated UTC `[start_ts, end_ts]` boundaries for a time filter preset."""
    if full_df.empty:
        raise ValueError("Cannot resolve time window on an empty sensor DataFrame.")

    min_ts = full_df["timestamp"].min().to_pydatetime()
    max_ts = full_df["timestamp"].max().to_pydatetime()
    if min_ts.tzinfo is None:
        min_ts = min_ts.replace(tzinfo=UTC)
    if max_ts.tzinfo is None:
        max_ts = max_ts.replace(tzinfo=UTC)

    if preset == "Last 6 Hours":
        return max(min_ts, max_ts - timedelta(hours=6)), max_ts
    if preset == "Last 24 Hours":
        return max(min_ts, max_ts - timedelta(hours=24)), max_ts
    if preset == "Custom Date Range" and custom_start_date and custom_end_date:
        if custom_end_date < custom_start_date:
            raise ValueError("End Date must be on or after Start Date.")
        return (
            datetime.combine(custom_start_date, time.min, tzinfo=UTC),
            datetime.combine(custom_end_date, time.max, tzinfo=UTC),
        )
    return min_ts, max_ts


def build_sensor_monitoring_figure(
    df: pd.DataFrame,
    *,
    machine_id: str,
    sensor: str,
    sensor_cfg: dict[str, Any],
    anomalies_df: pd.DataFrame,
    maint_df: pd.DataFrame,
    color_index: int = 0,
) -> go.Figure:
    """Build an interactive Plotly time-series chart with bounds, anomalies, and maintenance."""
    spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
    entry = sensor_cfg.get(sensor, {}) if isinstance(sensor_cfg.get(sensor), dict) else {}
    unit = str(entry.get("unit") or spec.unit)
    warn_low = entry.get("warn_low", spec.warn_low)
    warn_high = entry.get("warn_high", spec.warn_high)
    line_color = INDUSTRIAL_CHART_COLORS[color_index % len(INDUSTRIAL_CHART_COLORS)]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df[sensor],
            mode="lines",
            name=f"{sensor} ({unit})",
            line={"color": line_color, "width": 2},
            hovertemplate="%{x|%Y-%m-%d %H:%M UTC}<br>%{y:.3f} " + unit + "<extra></extra>",
        )
    )

    y_vals = pd.to_numeric(df[sensor], errors="coerce").dropna()
    y_min = float(y_vals.min()) if not y_vals.empty else 0.0
    y_max = float(y_vals.max()) if not y_vals.empty else 1.0

    if warn_high is not None and float(warn_high) > 0:
        wh = float(warn_high)
        fig.add_hline(
            y=wh,
            line_dash="dash",
            line_color="#D97706",
            annotation_text=f"warn_high ({wh:g} {unit})",
            annotation_position="top right",
        )
        if y_max > wh:
            fig.add_hrect(
                y0=wh,
                y1=max(y_max * 1.03, wh + 1e-6),
                fillcolor="#FEF3C7",
                opacity=0.25,
                line_width=0,
            )

    if warn_low is not None:
        wl = float(warn_low)
        fig.add_hline(
            y=wl,
            line_dash="dash",
            line_color="#D97706",
            annotation_text=f"warn_low ({wl:g} {unit})",
            annotation_position="bottom right",
        )
        if y_min < wl:
            fig.add_hrect(
                y0=min(y_min * 0.97, wl - 1e-6),
                y1=wl,
                fillcolor="#FEF3C7",
                opacity=0.25,
                line_width=0,
            )

    if not anomalies_df.empty and "timestamp" in anomalies_df.columns:
        matched = df.merge(
            anomalies_df[["timestamp", "anomaly_score", "review_status"]],
            on="timestamp",
            how="inner",
        )
        if not matched.empty:
            fig.add_trace(
                go.Scatter(
                    x=matched["timestamp"],
                    y=matched[sensor],
                    mode="markers",
                    name="Flagged Anomaly",
                    customdata=matched[["anomaly_score", "review_status"]].to_numpy(),
                    marker={
                        "size": 9,
                        "symbol": "x",
                        "color": "#DC2626",
                        "line": {"width": 1.5, "color": "#991B1B"},
                    },
                    hovertemplate=(
                        "Anomaly at %{x|%Y-%m-%d %H:%M UTC}<br>"
                        "Value: %{y:.3f} " + unit + "<br>"
                        "IF Score: %{customdata[0]:.4f} (%{customdata[1]})<extra></extra>"
                    ),
                )
            )

    if not maint_df.empty and "event_date" in maint_df.columns:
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
                line={"dash": "dot", "width": 1.8, "color": "#0F4C81"},
            )
            fig.add_annotation(
                x=x_iso,
                y=1.0,
                yref="paper",
                text=str(m_row["action"]),
                showarrow=False,
                yanchor="bottom",
                font={"size": 10, "color": "#0F4C81"},
            )

    apply_industrial_chart_style(
        fig,
        title=f"{machine_id} — {sensor.title()} ({unit})",
        height=360,
        xaxis_title="Timestamp (UTC)",
        yaxis_title=f"{sensor} ({unit})",
    )
    fig.update_xaxes(
        rangeslider={"visible": True, "thickness": 0.08},
        rangeselector={
            "buttons": [
                {"count": 6, "label": "6h", "step": "hour", "stepmode": "backward"},
                {"count": 24, "label": "24h", "step": "hour", "stepmode": "backward"},
                {"step": "all", "label": "All"},
            ]
        },
    )
    return fig


def render_monitoring_page() -> None:
    """Render machine selector, time/sensor filters, data quality, and Plotly trends."""
    render_app_header(
        "Sensor Monitoring",
        "Interactive multi-sensor time-series analysis with thresholds, anomalies, and maintenance markers",
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=False)
    except MonitoringServiceError as exc:
        render_error_state(str(exc))
        return

    if not machines:
        render_empty_state(
            "No machines registered yet.",
            suggestion="Load demo data on Fleet Overview or register a machine in Machine Registry.",
        )
        return

    machine_ids = [m["machine_id"] for m in machines]
    default_idx = 0
    saved_machine = st.session_state.get("selected_machine")
    if saved_machine in machine_ids:
        default_idx = machine_ids.index(saved_machine)

    selected_machine = st.selectbox(
        "Machine",
        machine_ids,
        index=default_idx,
        key="mon_machine",
    )
    st.session_state["selected_machine"] = selected_machine

    try:
        full_payload = monitoring_service.get_monitoring_payload(selected_machine)
    except MonitoringServiceError as exc:
        render_error_state(str(exc))
        return

    render_status_badges_bar(
        freshness_status=full_payload["freshness_status"],
        contains_synthetic=full_payload["contains_synthetic_data"],
    )
    render_synthetic_data_banner(full_payload["contains_synthetic_data"])

    freshness_text = render_freshness_badge(full_payload["freshness_status"])
    latest_ts = full_payload["latest_timestamp"]
    latest_str = latest_ts.strftime("%Y-%m-%d %H:%M:%S UTC") if latest_ts else "None"

    full_df = full_payload["readings_df"]
    if full_df.empty:
        render_empty_state(
            f"No sensor readings recorded for `{selected_machine}` yet.",
            suggestion="Upload CSV sensor logs on CSV Upload & Preview or re-seed demo data.",
        )
        return

    min_date = full_df["timestamp"].min().date()
    max_date = full_df["timestamp"].max().date()
    available_sensors = full_payload["available_sensors"]

    render_section_heading(
        "Filter Controls",
        "Adjust time horizon and sensor channels (zoom, pan, and range slider enabled on all charts)",
    )
    f1, f2 = st.columns([1.2, 1.8])
    preset = f1.radio(
        "Quick Time Horizon",
        list(TIME_PRESETS),
        horizontal=True,
        key="mon_time_preset",
    )
    default_sensors = [
        s for s in ("temperature", "vibration", "voltage") if s in available_sensors
    ] or available_sensors[:2]
    selected_sensors = f2.multiselect(
        "Available Sensor Channels",
        options=available_sensors,
        default=default_sensors,
        key=f"mon_sensors_{selected_machine}",
    )

    custom_start = min_date
    custom_end = max_date
    if preset == "Custom Date Range":
        d1, d2 = st.columns(2)
        custom_start = d1.date_input(
            "Start Date", value=min_date, min_value=min_date, max_value=max_date
        )
        custom_end = d2.date_input(
            "End Date", value=max_date, min_value=min_date, max_value=max_date
        )

    try:
        start_dt, end_dt = resolve_monitoring_window(
            full_df,
            preset,
            custom_start_date=custom_start,
            custom_end_date=custom_end,
        )
    except ValueError as exc:
        render_error_state(str(exc), title="Invalid Date Range")
        return

    try:
        payload = monitoring_service.get_monitoring_payload(
            selected_machine, start_ts=start_dt, end_ts=end_dt
        )
    except MonitoringServiceError as exc:
        render_error_state(str(exc))
        return

    df = payload["readings_df"]
    missing_cells = (
        int(df[selected_sensors].isna().sum().sum())
        if not df.empty and selected_sensors
        else 0
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Dataset Freshness",
            full_payload["freshness_status"],
            delta=freshness_text,
            tone=full_payload["freshness_status"].lower(),
        )
    with k2:
        render_kpi_card("Latest Reading (UTC)", latest_str, tone="neutral")
    with k3:
        render_kpi_card(
            "Readings in Window",
            len(df),
            delta=f"{len(full_df)} total stored",
            tone="neutral",
        )
    with k4:
        render_kpi_card(
            "Missing Values (Selected)",
            missing_cells,
            delta=f"{len(payload['anomalies_df'])} anomaly marker(s)",
            tone="warning" if missing_cells > 0 else "healthy",
        )

    st.caption(
        f"Active window: `{start_dt.strftime('%Y-%m-%d %H:%M UTC')}` to "
        f"`{end_dt.strftime('%Y-%m-%d %H:%M UTC')}`"
    )

    if df.empty or not selected_sensors:
        render_empty_state(
            "No sensor readings or channels match the current filter criteria.",
            suggestion="Select at least one sensor channel or widen the active time horizon.",
        )
        return

    unavailable = [
        s
        for s in ILLUSTRATIVE_SENSOR_RANGES
        if s not in available_sensors
    ]
    if unavailable:
        st.caption(
            "Sensors with no populated data for this machine (hidden from selector): "
            + ", ".join(unavailable)
        )

    sensor_cfg = payload["machine"]["sensor_config"]
    anomalies_df = payload["anomalies_df"]
    maint_df = payload["maintenance_df"]

    rendered_charts = 0
    for idx, sensor in enumerate(selected_sensors):
        if sensor not in df.columns or df[sensor].isna().all():
            continue
        fig = build_sensor_monitoring_figure(
            df,
            machine_id=selected_machine,
            sensor=sensor,
            sensor_cfg=sensor_cfg,
            anomalies_df=anomalies_df,
            maint_df=maint_df,
            color_index=idx,
        )
        st.plotly_chart(fig, use_container_width=True)
        rendered_charts += 1

    if rendered_charts == 0:
        render_empty_state(
            "Selected sensor channels contain only missing values in this window.",
            suggestion="Switch back to All Available Data or choose another channel.",
        )


if __name__ == "__main__":
    render_monitoring_page()
