"""Module L: Non-destructive Hypothetical What-If Scenario Simulator Page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui import render_app_header
from src.services import investigation_service, monitoring_service
from src.services.investigation_service import (
    HYPOTHETICAL_LABEL,
    InvestigationServiceError,
)
from src.services.monitoring_service import MonitoringServiceError


def render_what_if_page() -> None:
    """Render side-by-side baseline vs hypothetical sensor scenario simulation."""
    render_app_header(
        "What-If Scenario Simulator",
        "Explore non-destructive sensor assumption sensitivity across rules and trained models",
    )
    st.warning(HYPOTHETICAL_LABEL)

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=True)
        cases = investigation_service.list_cases()
    except (MonitoringServiceError, InvestigationServiceError) as exc:
        st.error(str(exc))
        return

    if not machines:
        st.info("No registered machines available. Seed demo data or upload a CSV first.")
        return

    c_top1, c_top2, c_top3 = st.columns([2, 2, 1])
    machine_ids = [m["machine_id"] for m in machines]
    machine_id = c_top1.selectbox("Machine", machine_ids)

    machine_cases = [c for c in cases if c["machine_id"] == machine_id]
    case_options = ["(Full Machine History)"] + [
        f"#{c['id']} — {c['title']}" for c in machine_cases
    ]
    sel_case = c_top2.selectbox("Incident Window Scope", case_options)
    inv_id = (
        int(sel_case.split("—")[0].strip().lstrip("#"))
        if sel_case != "(Full Machine History)"
        else None
    )
    include_models = c_top3.checkbox("Include Saved ML Models", value=True)

    st.subheader("Hypothetical Sensor Overrides (In-Memory Only)")
    s1, s2, s3 = st.columns(3)
    temp_delta = float(
        s1.slider("Temperature Offset (°C)", min_value=-30.0, max_value=40.0, value=0.0, step=1.0)
    )
    vib_delta = float(
        s2.slider("Vibration Offset (mm/s RMS)", min_value=-3.0, max_value=6.0, value=0.0, step=0.2)
    )
    volt_delta = float(
        s3.slider("Voltage Offset (V)", min_value=-40.0, max_value=40.0, value=0.0, step=1.0)
    )

    s4, s5, s6 = st.columns(3)
    curr_delta = float(
        s4.slider("Current Offset (A)", min_value=-10.0, max_value=15.0, value=0.0, step=0.5)
    )
    rpm_delta = float(
        s5.slider("RPM Offset (rev/min)", min_value=-300.0, max_value=300.0, value=0.0, step=25.0)
    )
    load_scale = float(
        s6.slider("Load Multiplier (×)", min_value=0.5, max_value=1.5, value=1.0, step=0.05)
    )

    adjustments = {
        "temperature": {"delta": temp_delta},
        "vibration": {"delta": vib_delta},
        "voltage": {"delta": volt_delta},
        "current": {"delta": curr_delta},
        "rpm": {"delta": rpm_delta},
        "load": {"scale": load_scale},
    }

    try:
        result = investigation_service.simulate_what_if_scenario(
            machine_id,
            adjustments=adjustments,
            investigation_id=inv_id,
            include_models=include_models,
        )
    except InvestigationServiceError as exc:
        st.info(str(exc))
        return

    st.divider()
    st.warning(result["hypothetical_label"])
    st.markdown("**Explicit Scenario Assumptions:**")
    for note in result["assumptions"]:
        st.write(f"- {note}")

    base = result["baseline"]
    scen = result["scenario"]

    col_base, col_scen = st.columns(2)
    with col_base:
        st.subheader("Baseline (Stored Data)")
        st.metric("Rows Evaluated", base["row_count"])
        st.metric("Threshold Exceedance Rows", base["threshold_exceedance_rows"])
        if base["top_hypothesis"]:
            st.metric(
                "Top Rule Hypothesis",
                f"{base['top_hypothesis']['score']}/100",
                help=base["top_hypothesis"]["title"],
            )
            st.caption(base["top_hypothesis"]["title"])
        if base["ml_anomaly"]:
            st.caption(
                f"Isolation Forest Flagged: {base['ml_anomaly']['flagged_rows']}/"
                f"{base['ml_anomaly']['total_rows']} "
                f"(mean score {base['ml_anomaly']['mean_score']})"
            )
        if base["ml_classifier"]:
            st.caption(
                f"Classifier Latest Gated: `{base['ml_classifier']['latest_gated_prediction']}` "
                f"(conf {base['ml_classifier']['latest_confidence']})"
            )

    with col_scen:
        st.subheader("Hypothetical Scenario")
        st.metric("Rows Evaluated", scen["row_count"])
        st.metric(
            "Threshold Exceedance Rows",
            scen["threshold_exceedance_rows"],
            delta=scen["threshold_exceedance_rows"] - base["threshold_exceedance_rows"],
        )
        if scen["top_hypothesis"]:
            b_top = base["top_hypothesis"]["score"] if base["top_hypothesis"] else 0.0
            st.metric(
                "Top Rule Hypothesis",
                f"{scen['top_hypothesis']['score']}/100",
                delta=round(scen["top_hypothesis"]["score"] - b_top, 1),
                help=scen["top_hypothesis"]["title"],
            )
            st.caption(scen["top_hypothesis"]["title"])
        if scen["ml_anomaly"]:
            st.caption(
                f"Isolation Forest Flagged: {scen['ml_anomaly']['flagged_rows']}/"
                f"{scen['ml_anomaly']['total_rows']} "
                f"(mean score {scen['ml_anomaly']['mean_score']})"
            )
        if scen["ml_classifier"]:
            st.caption(
                f"Classifier Latest Gated: `{scen['ml_classifier']['latest_gated_prediction']}` "
                f"(conf {scen['ml_classifier']['latest_confidence']})"
            )

    if result["ml_notes"]:
        for m_note in result["ml_notes"]:
            st.caption(m_note)

    comp_df = pd.DataFrame(result["hypothesis_comparison"])
    if not comp_df.empty:
        fig = go.Figure(
            data=[
                go.Bar(
                    name="Baseline",
                    x=comp_df["title"],
                    y=comp_df["baseline_score"],
                ),
                go.Bar(
                    name="Hypothetical Scenario",
                    x=comp_df["title"],
                    y=comp_df["scenario_score"],
                ),
            ]
        )
        fig.update_layout(
            barmode="group",
            title="Baseline vs. Hypothetical Rule Hypothesis Scores",
            yaxis={"range": [0, 105], "title": "Score (0–100)"},
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render_what_if_page()
