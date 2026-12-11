"""Module H: Investigation Case Management Page."""

from __future__ import annotations

from datetime import UTC, date, datetime, time

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.ui import render_app_header
from src.config import SENSOR_COLUMNS
from src.services import investigation_service, monitoring_service
from src.services.investigation_service import (
    VALID_CASE_STATUSES,
    VALID_CORRELATION_METHODS,
    VALID_EVIDENCE_STANCES,
    VALID_EVIDENCE_TYPES,
    InvestigationServiceError,
)
from src.services.monitoring_service import MonitoringServiceError


def render_investigations_page() -> None:
    """Render failure investigation case CRUD, filtering, and audit workflow."""
    render_app_header(
        "Failure Investigations",
        "Create, track, and review post-event failure investigation cases",
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=False)
    except MonitoringServiceError as exc:
        st.error(str(exc))
        return

    if not machines:
        st.info("Register a machine or load synthetic demo data before opening cases.")
        return

    machine_ids = [m["machine_id"] for m in machines]

    f1, f2 = st.columns(2)
    filter_machine = f1.selectbox("Filter by Machine", ["All"] + machine_ids)
    filter_status = f2.selectbox("Filter by Status", ["All", *VALID_CASE_STATUSES])

    try:
        cases = investigation_service.list_cases(
            machine_id=None if filter_machine == "All" else filter_machine,
            status=None if filter_status == "All" else filter_status,
        )
    except InvestigationServiceError as exc:
        st.error(str(exc))
        return

    if cases:
        summary_df = pd.DataFrame(
            [
                {
                    "id": c["id"],
                    "machine_id": c["machine_id"],
                    "title": c["title"],
                    "status": c["status"],
                    "incident_start": c["incident_start"].strftime("%Y-%m-%d %H:%M UTC"),
                    "incident_end": c["incident_end"].strftime("%Y-%m-%d %H:%M UTC"),
                    "reviewed_by": c["reviewed_by"] or "-",
                }
                for c in cases
            ]
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
    else:
        st.info("No investigation cases match the current filters.")

    tab_new, tab_manage = st.tabs(["Open New Investigation Case", "Manage Selected Case"])

    with tab_new, st.form("new_case_form"):
        c1, c2 = st.columns(2)
        case_machine = c1.selectbox("Machine *", machine_ids, key="new_case_m")
        case_title = c2.text_input(
            "Case Title *", placeholder="e.g., Coolant Pump Alpha overheating event"
        )
        d1, d2, d3, d4 = st.columns(4)
        s_date = d1.date_input("Start Date", value=date(2026, 12, 1))
        s_time = d2.time_input("Start Time (UTC)", value=time(14, 0))
        e_date = d3.date_input("End Date", value=date(2026, 12, 1))
        e_time = d4.time_input("End Time (UTC)", value=time(21, 0))

        symptoms = st.text_area(
            "Observed Symptoms",
            placeholder="Describe operator alarms, abnormal heat, noise, or stoppage.",
        )
        notes = st.text_area("Initial Investigator Notes")

        if st.form_submit_button("Create Investigation Case", type="primary"):
            try:
                start_dt = datetime.combine(s_date, s_time, tzinfo=UTC)
                end_dt = datetime.combine(e_date, e_time, tzinfo=UTC)
                created = investigation_service.create_case(
                    machine_id=case_machine,
                    title=case_title,
                    incident_start=start_dt,
                    incident_end=end_dt,
                    observed_symptoms=symptoms or None,
                    notes=notes or None,
                )
                st.success(f"Created Investigation #{created['id']}: `{created['title']}`.")
                st.rerun()
            except InvestigationServiceError as exc:
                st.error(str(exc))

    with tab_manage:
        if not cases:
            st.caption("Create an investigation case first to manage or review it.")
            return
        case_map = {f"#{c['id']} — {c['title']} ({c['machine_id']})": c for c in cases}
        selected_label = st.selectbox("Select Case", list(case_map.keys()))
        sel = case_map[selected_label]

        st.caption(
            f"Created: `{sel['created_at'].strftime('%Y-%m-%d %H:%M UTC')}` | "
            f"Updated: `{sel['updated_at'].strftime('%Y-%m-%d %H:%M UTC')}` | "
            f"Reviewed by: `{sel['reviewed_by'] or 'Unreviewed'}`"
        )
        with st.form("edit_case_form"):
            e1, e2, e3 = st.columns(3)
            new_title = e1.text_input("Title", value=sel["title"])
            new_status = e2.selectbox(
                "Workflow Status",
                list(VALID_CASE_STATUSES),
                index=list(VALID_CASE_STATUSES).index(sel["status"]),
            )
            reviewer = e3.text_input(
                "Reviewed By",
                value=sel["reviewed_by"],
                placeholder="Engineer name",
            )
            new_symptoms = st.text_area("Observed Symptoms", value=sel["observed_symptoms"])
            new_notes = st.text_area("Investigator Notes", value=sel["notes"])
            if st.form_submit_button("Save Case Updates", type="primary"):
                try:
                    updated = investigation_service.update_case(
                        sel["id"],
                        title=new_title,
                        status=new_status,
                        observed_symptoms=new_symptoms,
                        notes=new_notes,
                        reviewed_by=reviewer or None,
                    )
                    st.success(
                        f"Updated Case #{updated['id']} (status: `{updated['status']}`)."
                    )
                    st.rerun()
                except InvestigationServiceError as exc:
                    st.error(str(exc))

        st.divider()
        st.subheader("Ranked Root-Cause Hypotheses (Rule Engine)")
        try:
            hyp_res = investigation_service.generate_case_hypotheses(sel["id"])
            st.info(hyp_res["disclaimer"])
            for hyp in hyp_res["hypotheses"]:
                header = (
                    f"{hyp['title']} — Score: {hyp['score']}/100 | "
                    f"{hyp['confidence_band']}"
                )
                with st.expander(header, expanded=hyp["score"] >= 40.0):
                    st.caption(
                        f"Status: `{hyp['status_label']}` | Raw: `{hyp['raw_score']}` | "
                        f"Contradiction penalty: `-{hyp['contradiction_penalty']}` | "
                        f"Data-quality penalty: `-{hyp['data_quality_penalty']}`"
                    )
                    if hyp["supporting_evidence"]:
                        st.markdown("**Supporting Evidence:**")
                        for s_item in hyp["supporting_evidence"]:
                            st.write(f"- {s_item}")
                    if hyp["contradicting_evidence"]:
                        st.markdown("**Contradicting Evidence:**")
                        for c_item in hyp["contradicting_evidence"]:
                            st.write(f"- {c_item}")
                    if hyp["missing_evidence"]:
                        st.markdown("**Missing / Data-Quality Gaps:**")
                        for m_item in hyp["missing_evidence"]:
                            st.write(f"- {m_item}")
                    if hyp["rule_breakdown"]:
                        st.dataframe(
                            pd.DataFrame(hyp["rule_breakdown"]),
                            use_container_width=True,
                            hide_index=True,
                        )
        except InvestigationServiceError as exc:
            st.error(str(exc))

        st.divider()
        st.subheader("Evidence Attachments & Investigator Notes")
        if st.button("Auto-Extract Window Anomalies & Threshold Exceedances"):
            try:
                ext = investigation_service.auto_extract_window_evidence(sel["id"])
                st.success(
                    f"Scanned {ext['candidates_found']} window signals; attached "
                    f"{ext['evidence_added']} new evidence items."
                )
                st.rerun()
            except InvestigationServiceError as exc:
                st.error(str(exc))

        try:
            evidence_rows = investigation_service.list_case_evidence(sel["id"])
            candidates = investigation_service.get_case_window_candidates(sel["id"])
        except InvestigationServiceError as exc:
            st.error(str(exc))
            return

        if evidence_rows:
            ev_df = pd.DataFrame(
                [
                    {
                        "id": e["id"],
                        "type": e["evidence_type"],
                        "stance": e["stance"],
                        "reading_id": e["reading_id"] or "-",
                        "anomaly_id": e["anomaly_id"] or "-",
                        "source_ts": e["source_timestamp"],
                        "description": e["description"],
                        "created_by": e["created_by"],
                    }
                    for e in evidence_rows
                ]
            )
            st.dataframe(ev_df, use_container_width=True, hide_index=True)
        else:
            st.caption("No evidence items attached to this case yet.")

        with st.form("attach_evidence_form"):
            a1, a2, a3 = st.columns(3)
            ev_type = a1.selectbox("Evidence Type", list(VALID_EVIDENCE_TYPES))
            ev_stance = a2.selectbox("Stance", list(VALID_EVIDENCE_STANCES))
            ev_author = a3.text_input("Created By", value="investigator")

            reading_opts = ["(None)"] + [
                f"#{r['id']} | {r['timestamp']}" for r in candidates["readings"][:100]
            ]
            anom_opts = ["(None)"] + [
                f"#{a['id']} | {a['timestamp']} (score={a['anomaly_score']})"
                for a in candidates["anomalies"][:100]
            ]
            l1, l2 = st.columns(2)
            sel_reading = l1.selectbox("Link Sensor Reading (optional)", reading_opts)
            sel_anom = l2.selectbox("Link Anomaly (optional)", anom_opts)
            ev_desc = st.text_area(
                "Evidence Description / Note *",
                placeholder="Describe sensor observation, anomaly link, or missing data.",
            )
            if st.form_submit_button("Attach Evidence"):
                r_id = (
                    int(sel_reading.split("|")[0].strip().lstrip("#"))
                    if sel_reading != "(None)"
                    else None
                )
                a_id = (
                    int(sel_anom.split("|")[0].strip().lstrip("#"))
                    if sel_anom != "(None)"
                    else None
                )
                try:
                    investigation_service.attach_evidence(
                        sel["id"],
                        evidence_type=ev_type,
                        stance=ev_stance,
                        description=ev_desc,
                        reading_id=r_id,
                        anomaly_id=a_id,
                        created_by=ev_author,
                    )
                    st.success("Attached evidence item.")
                    st.rerun()
                except InvestigationServiceError as exc:
                    st.error(str(exc))

        st.divider()
        st.subheader("Sensor Relationship & Lagged Cross-Correlation Analysis")
        rc1, rc2, rc3, rc4 = st.columns(4)
        corr_method = rc1.selectbox("Method", list(VALID_CORRELATION_METHODS))
        sensor_a = rc2.selectbox(
            "Lead / Source Sensor",
            list(SENSOR_COLUMNS),
            index=list(SENSOR_COLUMNS).index("vibration"),
        )
        sensor_b = rc3.selectbox(
            "Target Sensor",
            list(SENSOR_COLUMNS),
            index=list(SENSOR_COLUMNS).index("temperature"),
        )
        max_lag = int(rc4.slider("Max Lag Steps", min_value=1, max_value=12, value=6))
        try:
            rel = investigation_service.analyze_case_relationships(
                sel["id"],
                sensor_a=sensor_a,
                sensor_b=sensor_b,
                method=corr_method,
                max_lag=max_lag,
            )
            st.warning(rel["causation_warning"])
            if not rel["sufficient_data"]:
                st.warning(rel["warning"])
            else:
                if rel["warning"]:
                    st.info(rel["warning"])
                matrix_df = rel["matrix"]
                if not matrix_df.empty:
                    fig_heat = px.imshow(
                        matrix_df,
                        text_auto=".2f",
                        zmin=-1.0,
                        zmax=1.0,
                        color_continuous_scale="RdBu_r",
                        title=f"{corr_method.title()} Correlation Matrix (n={rel['sample_count']})",
                    )
                    st.plotly_chart(fig_heat, use_container_width=True)

                lag_rows = rel["lag_results"]
                if lag_rows:
                    lag_df = pd.DataFrame(lag_rows)
                    fig_lag = px.bar(
                        lag_df,
                        x="lag",
                        y="correlation",
                        hover_data=["sample_count", "interpretation"],
                        title=f"Lagged Cross-Correlation: {sensor_a} vs {sensor_b}",
                    )
                    fig_lag.update_yaxes(range=[-1.05, 1.05])
                    st.plotly_chart(fig_lag, use_container_width=True)
                    if rel["peak_lag"] is not None:
                        pk = rel["peak_lag"]
                        st.caption(
                            f"Peak absolute correlation: {pk['correlation']} at lag {pk['lag']} "
                            f"({pk['interpretation']}, n={pk['sample_count']})."
                        )
        except InvestigationServiceError as exc:
            st.error(str(exc))


if __name__ == "__main__":
    render_investigations_page()
