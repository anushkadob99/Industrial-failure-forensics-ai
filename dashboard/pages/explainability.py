"""Module M: ML Model Explainability & Deterministic Rule Traceability Page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.ui import render_app_header
from src.services import investigation_service, monitoring_service
from src.services.investigation_service import (
    MODEL_LIMITATIONS_NOTE,
    InvestigationServiceError,
)
from src.services.monitoring_service import MonitoringServiceError


def render_explainability_page() -> None:
    """Render Random Forest feature importance, baseline deltas, and rule traceability."""
    render_app_header(
        "Explainability & Rule Traceability",
        "Inspect global/permutation ML feature importance, baseline deltas, and deterministic rule evidence",
    )
    st.info(MODEL_LIMITATIONS_NOTE)

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=True)
        cases = investigation_service.list_cases()
    except (MonitoringServiceError, InvestigationServiceError) as exc:
        st.error(str(exc))
        return

    if not machines:
        st.info("No registered machines found. Seed demo data or upload a CSV first.")
        return

    scope_options = [f"Case #{c['id']} — {c['title']} ({c['machine_id']})" for c in cases] + [
        f"Machine: {m['machine_id']} ({m['name']})" for m in machines
    ]
    selected_scope = st.selectbox("Target Case or Machine", scope_options)

    inv_id: int | None = None
    machine_id: str | None = None
    if selected_scope.startswith("Case #"):
        inv_id = int(selected_scope.split("—")[0].replace("Case #", "").strip())
    else:
        machine_id = selected_scope.replace("Machine:", "").split("(")[0].strip()

    try:
        report = investigation_service.get_explainability_report(
            investigation_id=inv_id, machine_id=machine_id
        )
    except InvestigationServiceError as exc:
        st.error(str(exc))
        return

    clf_exp = report["classifier_explainability"]
    st.subheader("1. Random Forest Global & Permutation Feature Importance")
    if not clf_exp["available"]:
        st.info(clf_exp["note"])
    else:
        st.caption(clf_exp["note"])
        feat_df = pd.DataFrame(clf_exp["feature_importances"])
        if not feat_df.empty:
            fig_imp = px.bar(
                feat_df.iloc[::-1],
                x="mdi_importance",
                y="feature",
                color="base_sensor",
                orientation="h",
                hover_data=["permutation_importance", "permutation_std"],
                title="Top Classifier Engineered Feature Importance (MDI)",
            )
            st.plotly_chart(fig_imp, use_container_width=True)
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

        sensor_df = pd.DataFrame(clf_exp["sensor_summary"])
        if not sensor_df.empty:
            st.markdown("**Aggregated Sensor-Channel Importance**")
            st.dataframe(sensor_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("2. Observed Case Feature Values vs. Baseline Reference")
    deltas = report["baseline_deltas"]
    if not deltas:
        st.info("No sensor readings available inside the selected window.")
    else:
        delta_df = pd.DataFrame(deltas)
        fig_delta = px.bar(
            delta_df,
            x="sensor",
            y="z_score_vs_baseline",
            color="z_score_vs_baseline",
            color_continuous_scale="RdBu_r",
            hover_data=["baseline_median", "case_mean", "case_peak", "warn_bounds"],
            title=f"Standardized Deviation vs. Baseline Reference ({report['machine_id']})",
        )
        st.plotly_chart(fig_delta, use_container_width=True)
        st.dataframe(delta_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("3. Deterministic Rule & Evidence ID Breakdown")
    rules = report["rule_traceability"]
    if not rules:
        st.caption("No deterministic rules triggered for this window.")
    else:
        st.dataframe(pd.DataFrame(rules), use_container_width=True, hide_index=True)

    if report["attached_evidence"]:
        st.markdown("**Linked Investigation Evidence Records**")
        st.dataframe(
            pd.DataFrame(report["attached_evidence"]),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    render_explainability_page()
