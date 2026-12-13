"""Module F & G: Interactive Anomaly Detection & Fault Classification Analysis Page."""

from __future__ import annotations

import math
from datetime import UTC, datetime, time
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui import (
    INDUSTRIAL_CHART_COLORS,
    apply_industrial_chart_style,
    get_status_style,
    render_app_header,
    render_empty_state,
    render_error_state,
    render_kpi_card,
    render_section_heading,
    render_status_badges_bar,
    render_synthetic_data_banner,
)
from src.config import CLASSIFIER_UNCERTAIN_THRESHOLD, SENSOR_COLUMNS
from src.services import anomaly_service, monitoring_service
from src.services.anomaly_service import (
    VALID_REVIEW_STATUSES,
    AnomalyServiceError,
)
from src.services.monitoring_service import (
    MonitoringServiceError,
    evaluate_reading_thresholds,
)

SEVERITY_LEVELS: tuple[str, ...] = ("high", "moderate", "low")


def filter_anomalies_by_severity(
    rows: list[dict[str, Any]],
    severities: list[str] | tuple[str, ...],
) -> list[dict[str, Any]]:
    """Filter enriched anomaly rows by allowed severity tier."""
    allowed = {s.strip().lower() for s in severities if s and s.strip()}
    if not allowed:
        return []
    return [r for r in rows if str(r.get("severity", "")).lower() in allowed]


def compute_anomaly_kpis(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Compute exact summary counts from filtered anomaly records."""
    return {
        "total": len(rows),
        "high": sum(1 for r in rows if r.get("severity") == "high"),
        "moderate": sum(1 for r in rows if r.get("severity") == "moderate"),
        "low": sum(1 for r in rows if r.get("severity") == "low"),
        "unreviewed": sum(1 for r in rows if r.get("review_status") == "unreviewed"),
        "confirmed": sum(1 for r in rows if r.get("review_status") == "confirmed"),
        "false_positive": sum(
            1 for r in rows if r.get("review_status") == "false_positive"
        ),
    }


def build_anomaly_breakdown_figures(rows: list[dict[str, Any]]) -> dict[str, go.Figure]:
    """Build interactive Plotly breakdown charts strictly from filtered anomaly records."""
    if not rows:
        return {}

    # 1. By Machine
    m_counts: dict[str, int] = {}
    s_counts: dict[str, int] = {}
    sev_counts = {"high": 0, "moderate": 0, "low": 0}
    for row in rows:
        m_id = str(row.get("machine_id") or "Unknown")
        m_counts[m_id] = m_counts.get(m_id, 0) + 1
        sensors = row.get("contributing_sensors") or []
        if sensors:
            for s in sensors:
                s_counts[s] = s_counts.get(s, 0) + 1
        else:
            s_counts["multi-sensor / unattributed"] = (
                s_counts.get("multi-sensor / unattributed", 0) + 1
            )
        sev = str(row.get("severity") or "low").lower()
        sev_counts[sev] = sev_counts.get(sev, 0) + 1

    fig_machine = go.Figure(
        data=[
            go.Bar(
                x=list(m_counts.keys()),
                y=list(m_counts.values()),
                marker_color=INDUSTRIAL_CHART_COLORS[0],
                hovertemplate="Machine %{x}: %{y} anomaly(ies)<extra></extra>",
            )
        ]
    )
    apply_industrial_chart_style(
        fig_machine,
        title="Flagged Anomalies by Machine",
        height=300,
        xaxis_title="Machine ID",
        yaxis_title="Count",
        hovermode="x",
        show_legend=False,
    )

    sensor_items = sorted(s_counts.items(), key=lambda kv: kv[1], reverse=True)
    fig_sensor = go.Figure(
        data=[
            go.Bar(
                x=[k for k, _ in sensor_items],
                y=[v for _, v in sensor_items],
                marker_color=INDUSTRIAL_CHART_COLORS[1],
                hovertemplate="Channel %{x}: %{y} attribution(s)<extra></extra>",
            )
        ]
    )
    apply_industrial_chart_style(
        fig_sensor,
        title="Contributing Sensor Channels",
        height=300,
        xaxis_title="Sensor Channel",
        yaxis_title="Flagged Count",
        hovermode="x",
        show_legend=False,
    )

    sev_labels = ["High", "Moderate", "Low"]
    sev_vals = [sev_counts["high"], sev_counts["moderate"], sev_counts["low"]]
    sev_colors = [get_status_style(lbl)["accent"] for lbl in sev_labels]
    fig_severity = go.Figure(
        data=[
            go.Pie(
                labels=sev_labels,
                values=sev_vals,
                hole=0.55,
                sort=False,
                marker={"colors": sev_colors, "line": {"color": "#FFFFFF", "width": 2}},
                textinfo="label+value",
                hovertemplate="%{label}: %{value} anomaly(ies) (%{percent})<extra></extra>",
            )
        ]
    )
    apply_industrial_chart_style(
        fig_severity,
        title="Severity Distribution",
        height=300,
        hovermode="closest",
        show_legend=True,
    )
    fig_severity.update_layout(
        legend={"orientation": "h", "y": -0.08, "x": 0.5, "xanchor": "center"},
        margin={"l": 16, "r": 16, "t": 52, "b": 56},
    )
    fig_severity.update_xaxes(showgrid=False, showticklabels=False, zeroline=False, title_text="")
    fig_severity.update_yaxes(showgrid=False, showticklabels=False, zeroline=False, title_text="")

    fig_timeline = go.Figure()
    for sev_key in SEVERITY_LEVELS:
        subset = [r for r in rows if r.get("severity") == sev_key and r.get("timestamp") is not None]
        if not subset:
            continue
        fig_timeline.add_trace(
            go.Scatter(
                x=[r["timestamp"] for r in subset],
                y=[r.get("anomaly_score") for r in subset],
                mode="markers",
                name=f"{sev_key.title()} severity",
                marker={
                    "size": 10,
                    "color": get_status_style(sev_key)["accent"],
                    "symbol": "diamond" if sev_key == "high" else "circle",
                },
                customdata=[
                    [r["id"], r["machine_id"], r["prediction_status"], r["explanation"]]
                    for r in subset
                ],
                hovertemplate=(
                    "Anomaly #%{customdata[0]} (%{customdata[1]})<br>"
                    "%{x|%Y-%m-%d %H:%M UTC}<br>"
                    "IF Score: %{y:.4f}<br>"
                    "Status: %{customdata[2]}<extra></extra>"
                ),
            )
        )
    fig_timeline.add_hline(y=0.0, line_dash="dash", line_color="#64748B")
    apply_industrial_chart_style(
        fig_timeline,
        title="Filtered Anomaly Timeline (Decision Scores)",
        height=320,
        xaxis_title="Timestamp (UTC)",
        yaxis_title="Isolation Forest Score",
        hovermode="closest",
    )

    return {
        "by_machine": fig_machine,
        "by_sensor": fig_sensor,
        "by_severity": fig_severity,
        "timeline": fig_timeline,
    }


def inspect_anomaly_context(
    anomaly_row: dict[str, Any],
    readings_df: pd.DataFrame,
    sensor_config: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Build honest sensor-level comparison for an anomaly without inventing missing data."""
    reading_vals: dict[str, Any] | None = None
    target_ts = anomaly_row.get("timestamp")

    if not readings_df.empty and target_ts is not None and "timestamp" in readings_df.columns:
        matched = readings_df[readings_df["timestamp"] == target_ts]
        if not matched.empty:
            row0 = matched.iloc[0]
            reading_vals = {
                s: row0[s] if s in matched.columns else None for s in SENSOR_COLUMNS
            }

    channel_statuses, _ = evaluate_reading_thresholds(reading_vals, sensor_config)

    baseline_stats: dict[str, dict[str, float]] = {}
    if not readings_df.empty:
        for sensor in SENSOR_COLUMNS:
            if sensor not in readings_df.columns:
                continue
            vals = pd.to_numeric(readings_df[sensor], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) >= 2:
                baseline_stats[sensor] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=0)),
                }

    rows: list[dict[str, Any]] = []
    for ch in channel_statuses:
        sensor = ch["sensor"]
        val = ch["value"]
        stat = baseline_stats.get(sensor)
        z_txt = "-"
        mean_txt = "-"
        if stat is not None:
            mean_txt = f"{stat['mean']:.3f}"
            if val is not None and stat["std"] > 1e-9:
                z_val = (float(val) - stat["mean"]) / stat["std"]
                if math.isfinite(z_val):
                    z_txt = f"{z_val:+.2f}σ"
        low_txt = "-" if ch["warn_low"] is None else f"{ch['warn_low']:g}"
        high_txt = "-" if ch["warn_high"] is None else f"{ch['warn_high']:g}"
        rows.append(
            {
                "sensor": sensor,
                "actual_value": (
                    f"{val} {ch['unit']}" if val is not None else "Unavailable"
                ),
                "configured_bounds": f"[{low_txt}, {high_txt}] {ch['unit']}",
                "baseline_mean": mean_txt,
                "baseline_deviation": z_txt,
                "threshold_status": (
                    f"BREACH ({ch['breach_bound']})"
                    if ch["status"] == "warning"
                    else ch["status"].title()
                ),
            }
        )
    return rows


def _reset_anomaly_filters() -> None:
    """Clear anomaly filter session-state keys safely."""
    for key in (
        "anom_filter_machine",
        "anom_filter_sensor",
        "anom_filter_status",
        "anom_filter_severity",
        "anom_use_date",
    ):
        st.session_state.pop(key, None)


def _render_isolation_forest_tab(machines: list[dict[str, Any]]) -> None:
    """Render Isolation Forest scoring, multi-axis filters, explanations, and review."""
    st.info(
        "**Statistical Anomaly != Confirmed Fault:** Isolation Forest identifies "
        "unusual multi-sensor combinations relative to a historical baseline. "
        "Statistical predictions remain unverified until reviewed against engineering evidence."
    )

    machine_ids = [m["machine_id"] for m in machines]
    default_idx = 0
    saved_machine = st.session_state.get("selected_machine")
    if saved_machine in machine_ids:
        default_idx = machine_ids.index(saved_machine)

    with st.expander("Run New Chronological Isolation Forest Detection", expanded=False):
        target_run_machine = st.selectbox(
            "Target Machine for Scoring Run",
            machine_ids,
            index=default_idx,
            key="anom_machine",
        )
        c1, c2, c3 = st.columns(3)
        train_ratio = c1.slider(
            "Historical Baseline Fraction (Earlier Rows)",
            min_value=0.20,
            max_value=0.80,
            value=0.50,
            step=0.05,
            key="if_ratio",
        )
        contamination = c2.slider(
            "Contamination Policy",
            min_value=0.01,
            max_value=0.25,
            value=0.05,
            step=0.01,
            key="if_contam",
        )
        random_seed = int(
            c3.number_input("Random Seed", min_value=0, max_value=9999, value=42, key="if_seed")
        )
        if st.button("Run Chronological Isolation Forest", type="primary"):
            try:
                res = anomaly_service.detect_machine_anomalies(
                    target_run_machine,
                    train_ratio=train_ratio,
                    contamination=contamination,
                    random_seed=random_seed,
                )
                st.session_state["last_anomaly_run"] = res
                st.success(
                    f"Run #{res['model_run_id']} complete for `{target_run_machine}`: "
                    f"scored {res['evaluated_count']} later rows; flagged "
                    f"{res['anomaly_count']} statistical anomalies."
                )
            except AnomalyServiceError as exc:
                render_error_state(str(exc))

    last_run = st.session_state.get("last_anomaly_run")
    if last_run:
        scored_df = last_run["scored_df"]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=scored_df["timestamp"],
                y=scored_df["anomaly_score"],
                mode="lines",
                name="Isolation Forest score (lower = more unusual)",
                line={"color": INDUSTRIAL_CHART_COLORS[0], "width": 2},
            )
        )
        flagged = scored_df[scored_df["is_anomaly"]]
        if not flagged.empty:
            fig.add_trace(
                go.Scatter(
                    x=flagged["timestamp"],
                    y=flagged["anomaly_score"],
                    mode="markers",
                    name="Statistical Anomaly",
                    marker={"size": 8, "symbol": "x", "color": "#DC2626"},
                )
            )
        fig.add_hline(y=0.0, line_dash="dash", annotation_text="Score Threshold (0.0)")
        apply_industrial_chart_style(
            fig,
            title=f"{last_run['machine_id']} — Unseen Window Anomaly Scores (Run #{last_run['model_run_id']})",
            height=300,
            xaxis_title="Timestamp (UTC)",
            yaxis_title="Decision Function Score",
        )
        st.plotly_chart(fig, use_container_width=True)

    render_section_heading(
        "Filter Flagged Anomalies",
        "Filter persisted statistical detections across machines, channels, review states, severity, and time",
    )

    f1, f2, f3 = st.columns([1.6, 1.6, 0.8])
    filter_machine = f1.selectbox(
        "Machine",
        ["All Machines", *machine_ids],
        key="anom_filter_machine",
    )
    filter_sensor = f2.selectbox(
        "Contributing Sensor",
        ["All Sensors", *SENSOR_COLUMNS],
        key="anom_filter_sensor",
    )
    f3.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
    if f3.button("Reset Filters", key="anom_reset_btn", use_container_width=True):
        _reset_anomaly_filters()
        st.rerun()

    f4, f5 = st.columns(2)
    filter_statuses = f4.multiselect(
        "Review Status",
        options=list(VALID_REVIEW_STATUSES),
        default=list(VALID_REVIEW_STATUSES),
        key="anom_filter_status",
    )
    filter_severities = f5.multiselect(
        "Severity Tier",
        options=list(SEVERITY_LEVELS),
        default=list(SEVERITY_LEVELS),
        key="anom_filter_severity",
    )

    use_date = st.checkbox("Filter by Timestamp Window (UTC)", value=False, key="anom_use_date")
    start_dt: datetime | None = None
    end_dt: datetime | None = None
    if use_date:
        d1, d2 = st.columns(2)
        d_start = d1.date_input("From Date", value=datetime(2026, 12, 1, tzinfo=UTC).date(), key="anom_d_start")
        d_end = d2.date_input("To Date", value=datetime(2026, 12, 31, tzinfo=UTC).date(), key="anom_d_end")
        if d_end < d_start:
            render_error_state("To Date must be on or after From Date.", title="Invalid Date Range")
            return
        start_dt = datetime.combine(d_start, time.min, tzinfo=UTC)
        end_dt = datetime.combine(d_end, time.max, tzinfo=UTC)

    machine_arg = None if filter_machine == "All Machines" else filter_machine
    sensor_arg = None if filter_sensor == "All Sensors" else filter_sensor

    try:
        all_for_scope = anomaly_service.list_filtered_anomalies(
            machine_id=machine_arg,
            sensor=sensor_arg,
            start_ts=start_dt,
            end_ts=end_dt,
            review_status=None,
        )
    except AnomalyServiceError as exc:
        render_error_state(str(exc))
        return

    status_set = set(filter_statuses)
    status_filtered = [r for r in all_for_scope if r["review_status"] in status_set]
    filtered_rows = filter_anomalies_by_severity(status_filtered, filter_severities)

    if filter_machine != "All Machines":
        try:
            mon_sample = monitoring_service.get_monitoring_payload(filter_machine)
            render_synthetic_data_banner(mon_sample["contains_synthetic_data"])
        except MonitoringServiceError:
            pass

    kpis = compute_anomaly_kpis(filtered_rows)
    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Total Anomalies", kpis["total"], tone="neutral")
    with k2:
        render_kpi_card(
            "High Severity",
            kpis["high"],
            tone="critical" if kpis["high"] > 0 else "neutral",
        )
    with k3:
        render_kpi_card(
            "Moderate Severity",
            kpis["moderate"],
            tone="warning" if kpis["moderate"] > 0 else "neutral",
        )

    k4, k5, k6 = st.columns(3)
    with k4:
        render_kpi_card("Low Severity", kpis["low"], tone="info" if kpis["low"] > 0 else "neutral")
    with k5:
        render_kpi_card(
            "Unreviewed (ML Prediction)",
            kpis["unreviewed"],
            delta=f"{kpis['false_positive']} false positive(s)",
            tone="warning" if kpis["unreviewed"] > 0 else "neutral",
        )
    with k6:
        render_kpi_card(
            "Confirmed Failures",
            kpis["confirmed"],
            tone="critical" if kpis["confirmed"] > 0 else "healthy",
        )

    if not filtered_rows:
        render_empty_state(
            "No flagged anomalies match the active filters.",
            suggestion="Run Isolation Forest detection above or clear active filters to inspect stored anomalies.",
        )
        return

    render_section_heading(
        "Anomaly Distribution & Timeline",
        "Counts and timestamps reflect only anomalies matching the active filters",
    )
    figs = build_anomaly_breakdown_figures(filtered_rows)
    r1_left, r1_right = st.columns(2)
    r1_left.plotly_chart(figs["by_machine"], use_container_width=True)
    r1_right.plotly_chart(figs["by_sensor"], use_container_width=True)

    r2_left, r2_right = st.columns([1, 2])
    r2_left.plotly_chart(figs["by_severity"], use_container_width=True)
    r2_right.plotly_chart(figs["timeline"], use_container_width=True)

    render_section_heading(
        "Anomaly Investigation Table",
        "Statistical model predictions must be validated before confirming physical machine faults",
    )
    table_df = pd.DataFrame(
        [
            {
                "id": r["id"],
                "machine": r["machine_id"],
                "sensor": ", ".join(r["contributing_sensors"]) if r["contributing_sensors"] else "-",
                "timestamp": r["timestamp_str"],
                "score": r["anomaly_score"],
                "severity": r["severity"],
                "review_status": r["review_status"],
                "prediction_vs_confirmed": r["prediction_status"],
                "explanation": r["explanation"],
            }
            for r in filtered_rows
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    render_section_heading(
        "Why Was This Flagged? & Investigator Review",
        "Inspect channel readings, baseline shifts, configured limits, and record review decisions",
    )
    row_map = {
        f"#{r['id']} — {r['machine_id']} | {r['timestamp_str']} ({r['severity']})": r
        for r in filtered_rows
    }
    chosen_key = st.selectbox(
        "Select Anomaly to Inspect",
        list(row_map.keys()),
        key="anom_inspect_select",
    )
    selected_anom = row_map[chosen_key]

    render_status_badges_bar(
        health_status=selected_anom["severity"],
    )
    st.caption(
        f"**Anomaly #{selected_anom['id']}** | Machine: `{selected_anom['machine_id']}` | "
        f"IF Decision Score: `{selected_anom['anomaly_score']}` (threshold `{selected_anom['threshold_used']}`) | "
        f"Classification: **{selected_anom['prediction_status']}**"
    )
    st.info(f"**Explanation:** {selected_anom['explanation']}")

    try:
        m_payload = monitoring_service.get_monitoring_payload(selected_anom["machine_id"])
        context_rows = inspect_anomaly_context(
            selected_anom,
            m_payload["readings_df"],
            m_payload["machine"]["sensor_config"],
        )
        st.table(pd.DataFrame(context_rows))
    except MonitoringServiceError as exc:
        render_error_state(str(exc))

    with st.form("review_anomaly_form"):
        r1, r2 = st.columns(2)
        cur_status = selected_anom["review_status"]
        status_idx = (
            list(VALID_REVIEW_STATUSES).index(cur_status)
            if cur_status in VALID_REVIEW_STATUSES
            else 0
        )
        new_status = r1.selectbox(
            "Review Decision (Distinguishes Confirmed Failure vs False Positive)",
            list(VALID_REVIEW_STATUSES),
            index=status_idx,
        )
        notes = r2.text_input(
            "Reviewer Notes",
            value=selected_anom["reviewer_notes"],
            placeholder="e.g., Sensor glitch or confirmed thermal drift",
        )
        if st.form_submit_button("Update Review Status", type="primary"):
            try:
                anomaly_service.review_anomaly(
                    int(selected_anom["id"]),
                    review_status=new_status,
                    reviewer_notes=notes or None,
                )
                st.success(f"Updated Anomaly #{selected_anom['id']} to `{new_status}`.")
                st.rerun()
            except AnomalyServiceError as exc:
                render_error_state(str(exc))


def _render_persisted_model_runs() -> None:
    """Display persisted ModelRun records for Isolation Forest and Random Forest honestly."""
    render_section_heading(
        "Latest Persisted Model Runs (SQLite Registry)",
        "Metrics reflect historical persisted runs only; no metrics are fabricated when absent",
    )
    try:
        latest_rf = anomaly_service.get_latest_model_run(model_name="random_forest")
        latest_if = anomaly_service.get_latest_model_run(model_name="isolation_forest")
    except AnomalyServiceError as exc:
        render_error_state(str(exc))
        return

    if latest_rf is None and latest_if is None:
        render_empty_state(
            "No model runs persisted in the database yet.",
            suggestion="Run Isolation Forest or train the Random Forest classifier to persist a ModelRun record.",
        )
        return

    c_rf, c_if = st.columns(2)
    with c_rf:
        if latest_rf is None:
            render_empty_state("No Random Forest ModelRun persisted yet.")
        else:
            metrics = latest_rf["metrics"]
            render_kpi_card(
                f"Latest Random Forest Run #{latest_rf['id']}",
                f"Acc: {metrics.get('accuracy', 'N/A')} | F1: {metrics.get('macro_f1', 'N/A')}",
                delta=(
                    f"Version: {latest_rf['model_version']} | "
                    f"Uncertain: {metrics.get('uncertain_count', 'N/A')} | "
                    f"Provenance: {metrics.get('provenance', 'unknown')}"
                ),
                tone="warning" if metrics.get("is_synthetic_only") else "info",
            )
    with c_if:
        if latest_if is None:
            render_empty_state("No Isolation Forest ModelRun persisted yet.")
        else:
            metrics = latest_if["metrics"]
            render_kpi_card(
                f"Latest Isolation Forest Run #{latest_if['id']} ({latest_if['machine_id'] or 'Fleet'})",
                f"{metrics.get('anomaly_count', 0)} flagged / {metrics.get('evaluated_count', 0)} scored",
                delta=(
                    f"Version: {latest_if['model_version']} | "
                    f"Baseline rows: {metrics.get('baseline_count', 'N/A')}"
                ),
                tone="neutral",
            )


def _render_fault_classifier_tab() -> None:
    """Render time-aware Random Forest training, persisted ModelRuns, and uncertainty UI."""
    st.info(
        "Trains a supervised Random Forest classifier on earlier labelled readings "
        "and evaluates strictly on later unseen timestamps. Predictions with max "
        f"probability < {CLASSIFIER_UNCERTAIN_THRESHOLD:.2f} are marked `uncertain`."
    )

    _render_persisted_model_runs()
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    train_ratio = c1.slider(
        "Chronological Train Split",
        min_value=0.60,
        max_value=0.90,
        value=0.85,
        step=0.05,
        key="rf_ratio",
    )
    gap_minutes = int(
        c2.number_input("Time Gap (minutes)", min_value=0, max_value=120, value=0)
    )
    conf_thresh = c3.slider(
        "Confidence Threshold",
        min_value=0.40,
        max_value=0.95,
        value=CLASSIFIER_UNCERTAIN_THRESHOLD,
        step=0.05,
        key="rf_conf",
    )
    rf_seed = int(
        c4.number_input("Random Seed", min_value=0, max_value=9999, value=42, key="rf_seed")
    )

    if st.button("Train & Evaluate Time-Aware Random Forest", type="primary"):
        try:
            rf_res = anomaly_service.train_fault_classifier_from_db(
                train_ratio=train_ratio,
                gap_minutes=gap_minutes,
                random_seed=rf_seed,
                confidence_threshold=conf_thresh,
            )
            st.session_state["last_rf_run"] = rf_res
        except AnomalyServiceError as exc:
            render_error_state(str(exc))

    rf_run = st.session_state.get("last_rf_run")
    if not rf_run:
        st.caption(
            "Click above to train and evaluate a new Random Forest run on "
            "available provenance-labelled readings."
        )
        return

    if rf_run["is_synthetic_only"]:
        st.warning(
            "**Simulator-Only Metrics:** Trained on `synthetic_demo` labels. "
            "These metrics verify pipeline behavior only and do NOT establish "
            "accuracy on real industrial equipment."
        )

    ev = rf_run["evaluation"]
    st.caption(ev["confidence_note"])

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_kpi_card("Accuracy", f"{ev['accuracy']:.3f}", tone="info")
    with m2:
        render_kpi_card("Macro Precision", f"{ev['macro_precision']:.3f}", tone="neutral")
    with m3:
        render_kpi_card("Macro Recall", f"{ev['macro_recall']:.3f}", tone="neutral")
    with m4:
        render_kpi_card("Macro F1", f"{ev['macro_f1']:.3f}", tone="neutral")
    with m5:
        render_kpi_card(
            "Uncertain Predictions",
            f"{ev['uncertain_count']} ({ev['uncertain_pct']}%)",
            tone="warning" if ev["uncertain_count"] > 0 else "healthy",
        )

    base = ev["always_normal_baseline"]
    st.caption(
        f"Always-Normal Baseline — Accuracy: `{base['accuracy']:.3f}`, "
        f"Macro F1: `{base['macro_f1']:.3f}` | Train rows: `{rf_run['train_count']}`, "
        f"Test rows: `{rf_run['test_count']}`, Run ID: `#{rf_run['model_run_id']}`"
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Per-Class Metrics")
        st.dataframe(
            pd.DataFrame(ev["per_class_metrics"]),
            use_container_width=True,
            hide_index=True,
        )
    with col_right:
        st.subheader("Confusion Matrix")
        cm_df = pd.DataFrame(
            ev["confusion_matrix"],
            index=ev["labels"],
            columns=ev["labels"],
        )
        fig_cm = px.imshow(
            cm_df,
            text_auto=True,
            labels={"x": "Predicted", "y": "Actual", "color": "Count"},
            color_continuous_scale="Blues",
        )
        apply_industrial_chart_style(
            fig_cm,
            title="Time-Aware Test Confusion Matrix",
            height=330,
            xaxis_title="Predicted",
            yaxis_title="Actual",
            hovermode="closest",
            show_legend=False,
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    st.subheader("Test Window Predictions (Confidence-Gated)")
    st.dataframe(
        rf_run["predictions_df"].head(100), use_container_width=True, hide_index=True
    )


def render_anomaly_analysis_page() -> None:
    """Render Anomaly Detection and Fault Classification tabs."""
    render_app_header(
        "Anomaly Detection & Fault Classification",
        "Chronological Isolation Forest analysis, explainability, and time-aware Random Forest evaluation",
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=False)
    except MonitoringServiceError as exc:
        render_error_state(str(exc))
        return

    if not machines:
        render_empty_state(
            "No machines available.",
            suggestion="Seed synthetic demo data on Fleet Overview or upload a sensor CSV first.",
        )
        return

    tab_if, tab_rf = st.tabs(
        ["Anomaly Detection (Isolation Forest)", "Fault Classification (Random Forest)"]
    )
    with tab_if:
        _render_isolation_forest_tab(machines)
    with tab_rf:
        _render_fault_classifier_tab()


if __name__ == "__main__":
    render_anomaly_analysis_page()
