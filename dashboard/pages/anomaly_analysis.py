"""Module F: Chronological Isolation Forest Anomaly Analysis Page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui import render_app_header, render_synthetic_data_banner
from src.services import anomaly_service, monitoring_service
from src.services.anomaly_service import AnomalyServiceError
from src.services.monitoring_service import MonitoringServiceError


def render_anomaly_analysis_page() -> None:
    """Render chronological Isolation Forest detection and review workflow."""
    render_app_header(
        "Anomaly Detection",
        "Train Isolation Forest on an earlier baseline window and score later unseen rows",
    )

    st.info(
        "**Statistical Anomaly != Confirmed Fault:** Isolation Forest identifies "
        "unusual multi-sensor combinations relative to a historical baseline. "
        "Review flagged rows alongside engineering thresholds before diagnosing a fault."
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=False)
    except MonitoringServiceError as exc:
        st.error(str(exc))
        return

    if not machines:
        st.info("No machines available. Seed demo data or upload a CSV first.")
        return

    selected_machine = st.selectbox(
        "Target Machine", [m["machine_id"] for m in machines], key="anom_machine"
    )

    try:
        mon = monitoring_service.get_monitoring_payload(selected_machine)
    except MonitoringServiceError as exc:
        st.error(str(exc))
        return

    render_synthetic_data_banner(mon["contains_synthetic_data"])

    if mon["readings_df"].empty:
        st.info(f"No sensor readings available for `{selected_machine}`.")
        return

    c1, c2, c3 = st.columns(3)
    train_ratio = c1.slider(
        "Historical Baseline Fraction (Earlier Rows)",
        min_value=0.20,
        max_value=0.80,
        value=0.50,
        step=0.05,
    )
    contamination = c2.slider(
        "Contamination Policy",
        min_value=0.01,
        max_value=0.25,
        value=0.05,
        step=0.01,
    )
    random_seed = int(c3.number_input("Random Seed", min_value=0, max_value=9999, value=42))

    if st.button("Run Chronological Isolation Forest", type="primary"):
        try:
            res = anomaly_service.detect_machine_anomalies(
                selected_machine,
                train_ratio=train_ratio,
                contamination=contamination,
                random_seed=random_seed,
            )
            st.session_state["last_anomaly_run"] = res
            st.success(
                f"Run #{res['model_run_id']} complete: trained on {res['baseline_count']} "
                f"baseline rows; scored {res['evaluated_count']} later rows; detected "
                f"{res['anomaly_count']} statistical anomalies and "
                f"{res['threshold_exceedance_count']} illustrative threshold exceedances."
            )
        except AnomalyServiceError as exc:
            st.error(str(exc))

    last_run = st.session_state.get("last_anomaly_run")
    if last_run and last_run.get("machine_id") == selected_machine:
        scored_df = last_run["scored_df"]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=scored_df["timestamp"],
                y=scored_df["anomaly_score"],
                mode="lines",
                name="Isolation Forest score (lower = more unusual)",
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
                    marker={"size": 8, "symbol": "x"},
                )
            )
        fig.add_hline(y=0.0, line_dash="dash", annotation_text="Score Threshold (0.0)")
        fig.update_layout(
            title=f"{selected_machine} — Unseen Window Anomaly Scores",
            xaxis_title="Timestamp (UTC)",
            yaxis_title="Decision Function Score",
            height=340,
        )
        st.plotly_chart(fig, use_container_width=True)

        compare_cols = [
            c
            for c in [
                "timestamp",
                "anomaly_score",
                "is_anomaly",
                "has_threshold_exceedance",
                "threshold_exceedances",
            ]
            if c in scored_df.columns
        ]
        interesting = scored_df[
            scored_df["is_anomaly"] | scored_df["has_threshold_exceedance"]
        ]
        if not interesting.empty:
            st.subheader("Statistical Anomalies vs. Engineering Thresholds")
            st.dataframe(
                interesting[compare_cols], use_container_width=True, hide_index=True
            )

    st.subheader("Stored Anomalies & Investigator Review")
    try:
        stored = anomaly_service.list_machine_anomalies(selected_machine)
        if not stored:
            st.caption("No persisted anomalies for this machine yet.")
            return
        st.dataframe(pd.DataFrame(stored), use_container_width=True, hide_index=True)

        anom_ids = [a["id"] for a in stored]
        with st.form("review_anomaly_form"):
            r1, r2 = st.columns(2)
            target_id = r1.selectbox("Anomaly ID", anom_ids)
            new_status = r2.selectbox(
                "Review Status", ["unreviewed", "confirmed", "false_positive"]
            )
            notes = st.text_input("Reviewer Notes", placeholder="e.g., Sensor glitch or confirmed drift")
            if st.form_submit_button("Update Review Status"):
                anomaly_service.review_anomaly(
                    int(target_id),
                    review_status=new_status,
                    reviewer_notes=notes or None,
                )
                st.success(f"Updated Anomaly #{target_id} to `{new_status}`.")
                st.rerun()
    except AnomalyServiceError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    render_anomaly_analysis_page()
