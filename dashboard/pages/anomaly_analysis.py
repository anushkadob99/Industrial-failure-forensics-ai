"""Module F & G: Anomaly Detection & Fault Classification Analysis Page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui import render_app_header, render_synthetic_data_banner
from src.config import CLASSIFIER_UNCERTAIN_THRESHOLD
from src.services import anomaly_service, monitoring_service
from src.services.anomaly_service import AnomalyServiceError
from src.services.monitoring_service import MonitoringServiceError


def _render_isolation_forest_tab(machines: list[dict]) -> None:
    """Render unsupervised chronological Isolation Forest detection & review."""
    st.info(
        "**Statistical Anomaly != Confirmed Fault:** Isolation Forest identifies "
        "unusual multi-sensor combinations relative to a historical baseline. "
        "Review flagged rows alongside engineering thresholds before diagnosing a fault."
    )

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
            notes = st.text_input(
                "Reviewer Notes", placeholder="e.g., Sensor glitch or confirmed drift"
            )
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


def _render_fault_classifier_tab() -> None:
    """Render time-aware Random Forest training, evaluation, and uncertainty UI."""
    st.info(
        "Trains a supervised Random Forest classifier on earlier labelled readings "
        "and evaluates strictly on later unseen timestamps. Predictions with max "
        f"probability < {CLASSIFIER_UNCERTAIN_THRESHOLD:.2f} are marked `uncertain`."
    )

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
            st.error(str(exc))

    rf_run = st.session_state.get("last_rf_run")
    if not rf_run:
        st.caption(
            "Click above to train and evaluate the Random Forest classifier on "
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
    m1.metric("Accuracy", f"{ev['accuracy']:.3f}")
    m2.metric("Macro Precision", f"{ev['macro_precision']:.3f}")
    m3.metric("Macro Recall", f"{ev['macro_recall']:.3f}")
    m4.metric("Macro F1", f"{ev['macro_f1']:.3f}")
    m5.metric("Uncertain Predictions", f"{ev['uncertain_count']} ({ev['uncertain_pct']}%)")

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
            title="Time-Aware Test Confusion Matrix",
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
        "Chronological Isolation Forest scoring and time-aware Random Forest evaluation",
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=False)
    except MonitoringServiceError as exc:
        st.error(str(exc))
        return

    if not machines:
        st.info("No machines available. Seed demo data or upload a CSV first.")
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
