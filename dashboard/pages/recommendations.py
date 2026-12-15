"""Phase 2: Evidence-Based Corrective Action Recommendations Dashboard Page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui import (
    apply_industrial_chart_style,
    format_status_badge_html,
    render_app_header,
    render_empty_state,
    render_error_state,
    render_kpi_card,
    render_section_heading,
    render_synthetic_data_banner,
)
from src.forensics.recommendations import (
    EVIDENCE_DISCLAIMER,
    LOTO_SAFETY_NOTICE,
    VALID_CONFIRMATION_STATUSES,
    VALID_PRIORITY_LEVELS,
)
from src.services import monitoring_service, recommendation_service
from src.services.monitoring_service import MonitoringServiceError
from src.services.recommendation_service import RecommendationServiceError

_CONFIRMATION_DISPLAY = {
    "pending_review": "Pending Technician Review",
    "technician_confirmed": "Technician Confirmed",
    "modified": "Modified / Field Action Taken",
    "dismissed_false_positive": "Dismissed (False Positive / Benign)",
}


def _priority_tone(priority: str) -> str:
    """Map recommendation priority level to UI color tone."""
    return {"High": "critical", "Medium": "warning", "Low": "low"}.get(
        priority, "neutral"
    )


def _confirmation_badge_key(status: str) -> str:
    """Map confirmation status to UI badge key."""
    if status == "technician_confirmed":
        return "confirmed"
    if status == "modified":
        return "healthy"
    if status == "dismissed_false_positive":
        return "false_positive"
    return "unreviewed"


def _build_priority_chart(items: list[dict]) -> go.Figure:
    """Build stacked Plotly bar chart of recommendations by machine and priority."""
    df = pd.DataFrame(items)
    machines = sorted(df["machine_id"].unique().tolist())
    colors = {"High": "#B91C1C", "Medium": "#B45309", "Low": "#1D4ED8"}
    fig = go.Figure()
    for prio in VALID_PRIORITY_LEVELS:
        counts = [
            int(((df["machine_id"] == m) & (df["priority"] == prio)).sum())
            for m in machines
        ]
        fig.add_trace(
            go.Bar(
                name=prio,
                x=machines,
                y=counts,
                marker_color=colors.get(prio, "#334155"),
            )
        )
    fig.update_layout(barmode="stack")
    apply_industrial_chart_style(
        fig,
        title="Advisory Recommendations by Machine & Priority",
        height=310,
        xaxis_title="Machine ID",
        yaxis_title="Recommendation Count",
        hovermode="x unified",
    )
    return fig


def render_recommendations_page() -> None:
    """Render Corrective Action Recommendation Engine & technician verification workflow."""
    render_app_header(
        "Maintenance Recommendations",
        "Evidence-grounded inspection steps and advisory corrective actions with technician confirmation",
    )
    st.warning(LOTO_SAFETY_NOTICE)

    try:
        overview = monitoring_service.get_fleet_overview()
    except MonitoringServiceError as exc:
        render_error_state(str(exc), title="Fleet Data Unavailable")
        return

    render_synthetic_data_banner(overview.get("contains_synthetic_data", False))
    machine_rows = overview.get("machine_rows", [])
    machine_ids = [r["machine_id"] for r in machine_rows]

    if not machine_ids:
        render_empty_state(
            "No registered machines exist in the database yet.",
            title="No Fleet Telemetry",
            suggestion="Seed the synthetic demo dataset on Fleet Overview or upload a CSV first.",
        )
        return

    render_section_heading(
        "1. Generate & Refresh Evidence-Based Recommendations",
        EVIDENCE_DISCLAIMER,
    )
    g1, g2 = st.columns([2.0, 1.5])
    with g1:
        gen_scope = st.selectbox(
            "Target Scope for Rule Evaluation",
            options=["ALL"] + machine_ids,
            format_func=lambda v: "All Enabled Fleet Machines" if v == "ALL" else v,
        )
    with g2:
        st.write("")
        st.write("")
        if st.button("Generate / Refresh Recommendations", type="primary"):
            try:
                if gen_scope == "ALL":
                    res = recommendation_service.generate_fleet_recommendations(persist=True)
                    st.success(
                        f"Evaluated {res['machines_evaluated']} machine(s): "
                        f"{res['total_generated']} active advisory recommendation(s) "
                        f"({res['persisted_new']} new, {res['updated_existing']} updated)."
                    )
                else:
                    res = recommendation_service.generate_recommendations_for_machine(
                        gen_scope, persist=True
                    )
                    if res["generated_count"] > 0:
                        st.success(
                            f"Generated {res['generated_count']} recommendation(s) for `{gen_scope}` "
                            f"({res['persisted_new']} new, {res['updated_existing']} updated)."
                        )
                    else:
                        st.info(res["message"])
            except RecommendationServiceError as exc:
                render_error_state(str(exc), title="Recommendation Generation Failed")

    render_section_heading(
        "2. Filter & Overview",
        "Inspect prioritized inspection steps separately from confirmed technician actions.",
    )
    f1, f2, f3 = st.columns(3)
    with f1:
        filter_machine = st.selectbox(
            "Filter by Machine",
            options=["ALL"] + machine_ids,
            format_func=lambda v: "All Machines" if v == "ALL" else v,
        )
    with f2:
        filter_priority = st.selectbox(
            "Filter by Priority",
            options=["ALL", *VALID_PRIORITY_LEVELS],
        )
    with f3:
        filter_status = st.selectbox(
            "Filter by Technician Confirmation",
            options=["ALL", *VALID_CONFIRMATION_STATUSES],
            format_func=lambda v: (
                "All Confirmation States"
                if v == "ALL"
                else _CONFIRMATION_DISPLAY.get(v, v)
            ),
        )

    try:
        items = recommendation_service.list_recommendations(
            machine_id=None if filter_machine == "ALL" else filter_machine,
            priority=None if filter_priority == "ALL" else filter_priority,
            confirmation_status=None if filter_status == "ALL" else filter_status,
        )
    except RecommendationServiceError as exc:
        render_error_state(str(exc), title="Unable to Load Recommendations")
        return

    high_cnt = sum(1 for r in items if r["priority"] == "High")
    pending_cnt = sum(1 for r in items if r["confirmation_status"] == "pending_review")
    confirmed_cnt = sum(
        1
        for r in items
        if r["confirmation_status"] in {"technician_confirmed", "modified"}
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Listed Recommendations", len(items), tone="neutral")
    with k2:
        render_kpi_card(
            "High Priority",
            high_cnt,
            tone="critical" if high_cnt > 0 else "healthy",
        )
    with k3:
        render_kpi_card(
            "Pending Review",
            pending_cnt,
            tone="warning" if pending_cnt > 0 else "healthy",
        )
    with k4:
        render_kpi_card("Technician Confirmed / Actioned", confirmed_cnt, tone="healthy")

    if not items:
        render_empty_state(
            "No persisted maintenance recommendations match the active filters.",
            title="No Matching Recommendations",
            suggestion="Click 'Generate / Refresh Recommendations' above to evaluate stored readings and anomalies, or relax filters.",
        )
        return

    st.plotly_chart(_build_priority_chart(items), use_container_width=True)

    render_section_heading(
        "3. Evidence-Grounded Corrective Action Cards",
        "Each card distinguishes observed telemetry facts, unverified candidate causes, advisory actions, and technician sign-off.",
    )
    for rec in items:
        header = (
            f"#{rec['id']} | {rec['machine_id']} | [{rec['priority']}] "
            f"{rec['detected_symptom']} — {_CONFIRMATION_DISPLAY.get(rec['confirmation_status'], rec['confirmation_status'])}"
        )
        with st.expander(header, expanded=(rec["priority"] == "High" and rec["confirmation_status"] == "pending_review")):
            badges = (
                format_status_badge_html(_priority_tone(rec["priority"]), prefix="Priority")
                + format_status_badge_html(
                    _confirmation_badge_key(rec["confirmation_status"]),
                    prefix="Status",
                )
            )
            st.markdown(badges, unsafe_allow_html=True)
            st.caption(
                f"Rule: `{rec['rule_code']}` | Evidence Strength: **{rec['evidence_strength']}** "
                f"({rec['evidence_score']:.1f}/100) | Created: {rec['created_at_str']}"
            )

            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("**A. Observed Sensor & Anomaly Evidence (Measured Facts)**")
                for line in rec["supporting_evidence"]:
                    st.markdown(f"- {line}")

                st.markdown("**B. Possible Root Causes (Unverified Hypotheses)**")
                for cause in rec["possible_causes"]:
                    st.markdown(f"- {cause}")

            with col_right:
                st.markdown("**C. Recommended Inspection Steps (Advisory)**")
                for idx, step in enumerate(rec["recommended_inspection_steps"], start=1):
                    st.markdown(f"{idx}. {step}")

                st.markdown("**D. Suggested Maintenance Action**")
                st.info(rec["suggested_action"])
                st.caption(rec["safety_notice"])

            st.divider()
            st.markdown("**E. Technician Confirmation & Verification Log**")
            with st.form(key=f"confirm_rec_{rec['id']}"):
                c1, c2 = st.columns(2)
                with c1:
                    new_status = st.selectbox(
                        "Technician Decision",
                        options=list(VALID_CONFIRMATION_STATUSES),
                        index=VALID_CONFIRMATION_STATUSES.index(
                            rec["confirmation_status"]
                        )
                        if rec["confirmation_status"] in VALID_CONFIRMATION_STATUSES
                        else 0,
                        format_func=lambda s: _CONFIRMATION_DISPLAY.get(s, s),
                    )
                with c2:
                    tech_name = st.text_input(
                        "Technician / Engineer Name",
                        value=rec["technician_name"],
                        placeholder="e.g., A. Sharma (Reliability Eng.)",
                    )
                tech_notes = st.text_area(
                    "Confirmed Physical Findings / Inspection Notes",
                    value=rec["technician_notes"],
                    placeholder="Record verified LOTO inspection findings, adjustments made, or false-positive reason.",
                    height=75,
                )
                if st.form_submit_button("Save Confirmation Status"):
                    try:
                        recommendation_service.update_recommendation_confirmation(
                            rec["id"],
                            confirmation_status=new_status,
                            technician_name=tech_name,
                            technician_notes=tech_notes,
                        )
                        st.success(f"Updated recommendation #{rec['id']} to `{new_status}`.")
                        st.rerun()
                    except RecommendationServiceError as exc:
                        render_error_state(str(exc), title="Confirmation Update Failed")

    render_section_heading(
        "4. Recommendation History & Traceability Table",
        "Complete audit view linking machines, anomaly IDs, investigation IDs, evidence strength, and technician sign-off.",
    )
    hist_df = pd.DataFrame(
        [
            {
                "id": r["id"],
                "machine_id": r["machine_id"],
                "priority": r["priority"],
                "rule_code": r["rule_code"],
                "detected_symptom": r["detected_symptom"],
                "evidence_strength": f"{r['evidence_strength']} ({r['evidence_score']:.1f})",
                "anomaly_id": r.get("anomaly_id"),
                "investigation_id": r.get("investigation_id"),
                "confirmation_status": r["confirmation_status"],
                "technician_name": r["technician_name"] or "-",
                "created_at": r["created_at_str"],
            }
            for r in items
        ]
    )
    st.dataframe(hist_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render_recommendations_page()
