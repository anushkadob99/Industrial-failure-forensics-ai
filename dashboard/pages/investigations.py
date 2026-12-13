"""Module H: Interactive Investigation Dashboard & Forensic Workspace Page."""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui import (
    INDUSTRIAL_CHART_COLORS,
    apply_industrial_chart_style,
    render_app_header,
    render_empty_state,
    render_error_state,
    render_kpi_card,
    render_section_heading,
    render_status_badges_bar,
)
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


def filter_evidence_rows(
    evidence_rows: list[dict[str, Any]],
    *,
    evidence_type: str | None = None,
    stance: str | None = None,
) -> list[dict[str, Any]]:
    """Filter attached investigation evidence items by type and stance."""
    clean_type = (
        evidence_type.strip()
        if evidence_type and evidence_type not in {"All", ""}
        else None
    )
    clean_stance = (
        stance.strip() if stance and stance not in {"All", ""} else None
    )
    filtered: list[dict[str, Any]] = []
    for row in evidence_rows:
        if clean_type is not None and row.get("evidence_type") != clean_type:
            continue
        if clean_stance is not None and row.get("stance") != clean_stance:
            continue
        filtered.append(row)
    return filtered


def build_cases_by_machine_figure(cases: list[dict[str, Any]]) -> go.Figure | None:
    """Create an interactive Plotly bar chart showing case count per machine."""
    if not cases:
        return None
    counts: dict[str, int] = {}
    for c in cases:
        m_id = str(c.get("machine_id") or "Unknown")
        counts[m_id] = counts.get(m_id, 0) + 1
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(counts.keys()),
                y=list(counts.values()),
                marker_color=INDUSTRIAL_CHART_COLORS[0],
                hovertemplate="Machine %{x}: %{y} case(s)<extra></extra>",
            )
        ]
    )
    apply_industrial_chart_style(
        fig,
        title="Investigation Cases by Machine",
        height=260,
        xaxis_title="Machine ID",
        yaxis_title="Case Count",
        hovermode="x",
        show_legend=False,
    )
    return fig


def build_case_timeline_figure(timeline: dict[str, Any], case_id: int) -> go.Figure | None:
    """Build an interactive Plotly incident event reconstruction figure."""
    events = timeline.get("events") or []
    if not events:
        return None
    plot_df = pd.DataFrame(
        [
            {
                "timestamp": e["timestamp"],
                "stage": e["stage"],
                "title": e["title"],
                "source": e["source"],
                "details": e["details"],
            }
            for e in events
        ]
    )
    fig = px.scatter(
        plot_df,
        x="timestamp",
        y="stage",
        color="stage",
        hover_name="title",
        hover_data=["source", "details"],
    )
    fig.update_traces(marker={"size": 12})
    apply_industrial_chart_style(
        fig,
        title=f"Case #{case_id} — Event Reconstruction Timeline",
        height=320,
        xaxis_title="Timestamp (UTC)",
        yaxis_title="Event Stage",
        hovermode="closest",
    )
    return fig


def _clear_case_filters() -> None:
    """Reset investigation search and dropdown filter keys."""
    for key in ("inv_search_query", "inv_filter_machine", "inv_filter_status"):
        st.session_state.pop(key, None)


def render_investigations_page() -> None:
    """Render investigation case search, KPIs, evidence explorer, hypotheses, timeline & correlations."""
    render_app_header(
        "Failure Investigations",
        "Search, track, and investigate post-event failures with traceable evidence",
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=False)
        all_cases = investigation_service.list_cases()
    except (MonitoringServiceError, InvestigationServiceError) as exc:
        render_error_state(str(exc))
        return

    if not machines:
        render_empty_state(
            "No machines registered yet.",
            suggestion="Register a machine or load synthetic demo data before opening investigation cases.",
        )
        return

    machine_ids = [m["machine_id"] for m in machines]
    machine_lookup = {m["machine_id"]: m for m in machines}

    open_cnt = sum(1 for c in all_cases if c["status"] == "open")
    review_cnt = sum(1 for c in all_cases if c["status"] == "in_review")
    closed_cnt = sum(1 for c in all_cases if c["status"] == "closed")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Cases", len(all_cases), tone="neutral")
    with k2:
        render_kpi_card("Open Cases", open_cnt, tone="warning" if open_cnt > 0 else "neutral")
    with k3:
        render_kpi_card(
            "In-Review Cases", review_cnt, tone="info" if review_cnt > 0 else "neutral"
        )
    with k4:
        render_kpi_card(
            "Closed Cases", closed_cnt, tone="healthy" if closed_cnt > 0 else "neutral"
        )

    fig_by_m = build_cases_by_machine_figure(all_cases)
    if fig_by_m is not None:
        st.plotly_chart(fig_by_m, use_container_width=True)

    render_section_heading(
        "Search & Filter Investigation Cases",
        "Filter by keyword (title, symptoms, notes, reviewer, ID), machine, or workflow status",
    )
    f1, f2, f3, f4 = st.columns([2.0, 1.1, 1.1, 0.8])
    search_query = f1.text_input(
        "Keyword Search",
        placeholder="Search title, symptoms, notes, #id...",
        key="inv_search_query",
    )
    filter_machine = f2.selectbox(
        "Filter by Machine", ["All"] + machine_ids, key="inv_filter_machine"
    )
    filter_status = f3.selectbox(
        "Filter by Status", ["All", *VALID_CASE_STATUSES], key="inv_filter_status"
    )
    if f4.button("Clear Filters", key="inv_clear_filters", use_container_width=True):
        _clear_case_filters()
        st.rerun()

    try:
        cases = investigation_service.list_cases(
            machine_id=None if filter_machine == "All" else filter_machine,
            status=None if filter_status == "All" else filter_status,
            search_query=search_query or None,
        )
    except InvestigationServiceError as exc:
        render_error_state(str(exc))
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
        render_empty_state(
            "No investigation cases match the current search and filters.",
            suggestion="Clear active filters or open a new investigation case below.",
        )

    tab_manage, tab_new = st.tabs(["Case Investigation Workspace", "Open New Investigation Case"])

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
                render_error_state(str(exc))

    with tab_manage:
        if not cases:
            render_empty_state(
                "No investigation cases selected or available.",
                suggestion="Create a case on the Open New Investigation Case tab or clear search filters.",
            )
            return

        case_map = {f"#{c['id']} — {c['title']} ({c['machine_id']})": c for c in cases}
        selected_label = st.selectbox("Select Case", list(case_map.keys()), key="inv_sel_case")
        sel = case_map[selected_label]
        mach_meta = machine_lookup.get(sel["machine_id"], {})

        render_section_heading(
            f"Case #{sel['id']} — {sel['title']}",
            (
                f"Machine: {sel['machine_id']} ({mach_meta.get('name', 'Unknown')} — "
                f"{mach_meta.get('machine_type', '-')}, {mach_meta.get('location') or '-'})"
            ),
        )
        render_status_badges_bar(
            health_status="Warning" if sel["status"] == "open" else ("RECENT" if sel["status"] == "in_review" else "Healthy"),
        )
        d_c1, d_c2, d_c3, d_c4 = st.columns(4)
        with d_c1:
            render_kpi_card("Case Status", sel["status"].upper(), tone="info" if sel["status"] == "in_review" else ("warning" if sel["status"] == "open" else "healthy"))
        with d_c2:
            render_kpi_card("Machine", sel["machine_id"], delta=mach_meta.get("name", ""), tone="neutral")
        with d_c3:
            render_kpi_card(
                "Incident Window",
                f"{sel['incident_start'].strftime('%Y-%m-%d %H:%M')}",
                delta=f"to {sel['incident_end'].strftime('%Y-%m-%d %H:%M UTC')}",
                tone="neutral",
            )
        with d_c4:
            render_kpi_card(
                "Audit & Review",
                sel["reviewed_by"] or "Unreviewed",
                delta=f"Updated {sel['updated_at'].strftime('%Y-%m-%d %H:%M UTC')}",
                tone="neutral",
            )

        st.caption(
            f"Created: `{sel['created_at'].strftime('%Y-%m-%d %H:%M UTC')}` | "
            f"Updated: `{sel['updated_at'].strftime('%Y-%m-%d %H:%M UTC')}` | "
            f"Observed Symptoms: {sel['observed_symptoms'] or 'None recorded'}"
        )
        if sel["notes"]:
            st.caption(f"Investigator Notes: {sel['notes']}")

        with (
            st.expander("Update Case Details & Review Audit", expanded=False),
            st.form("edit_case_form"),
        ):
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
                    render_error_state(str(exc))

        st.divider()
        render_section_heading(
            "Evidence Explorer & Traceability",
            "Filter attached evidence by type and stance or link readings/anomalies directly to this case",
        )
        if st.button("Auto-Extract Window Anomalies & Threshold Exceedances"):
            try:
                ext = investigation_service.auto_extract_window_evidence(sel["id"])
                st.success(
                    f"Scanned {ext['candidates_found']} window signals; attached "
                    f"{ext['evidence_added']} new evidence items."
                )
                st.rerun()
            except InvestigationServiceError as exc:
                render_error_state(str(exc))

        try:
            evidence_rows = investigation_service.list_case_evidence(sel["id"])
            candidates = investigation_service.get_case_window_candidates(sel["id"])
        except InvestigationServiceError as exc:
            render_error_state(str(exc))
            return

        ef1, ef2 = st.columns(2)
        ev_type_filter = ef1.selectbox(
            "Filter Evidence Type",
            ["All", *VALID_EVIDENCE_TYPES],
            key="inv_ev_type_filter",
        )
        ev_stance_filter = ef2.selectbox(
            "Filter Stance",
            ["All", *VALID_EVIDENCE_STANCES],
            key="inv_ev_stance_filter",
        )
        filtered_ev = filter_evidence_rows(
            evidence_rows,
            evidence_type=ev_type_filter,
            stance=ev_stance_filter,
        )

        if filtered_ev:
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
                    for e in filtered_ev
                ]
            )
            st.dataframe(ev_df, use_container_width=True, hide_index=True)
        else:
            render_empty_state(
                "No evidence items match the active filters for this case.",
                suggestion="Use Auto-Extract above or attach manual evidence below.",
            )

        with st.expander("Attach Manual Evidence or Remove Evidence Item", expanded=False):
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
                        render_error_state(str(exc))

            if evidence_rows:
                del_opts = {
                    f"#{e['id']} | {e['evidence_type']} | {e['description'][:50]}": e["id"]
                    for e in evidence_rows
                }
                del_choice = st.selectbox(
                    "Select Evidence Item to Remove",
                    list(del_opts.keys()),
                    key="inv_ev_delete_sel",
                )
                if st.button("Delete Selected Evidence Item", key="inv_ev_delete_btn"):
                    try:
                        investigation_service.remove_evidence(del_opts[del_choice])
                        st.success("Removed selected evidence item.")
                        st.rerun()
                    except InvestigationServiceError as exc:
                        render_error_state(str(exc))

        st.divider()
        render_section_heading(
            "Ranked Root-Cause Hypotheses (Rule Engine)",
            "Rule scores highlight candidate explanations — never treat a hypothesis as a verified root cause without engineering sign-off",
        )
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
                        f"Classification: `{hyp['status_label']}` (Candidate Hypothesis) | "
                        f"Raw: `{hyp['raw_score']}` | "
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
                        st.table(pd.DataFrame(hyp["rule_breakdown"]))
        except InvestigationServiceError as exc:
            render_error_state(str(exc))

        st.divider()
        render_section_heading(
            "Event Reconstruction Timeline",
            "Chronological sequence combining anomalies, maintenance actions, data gaps, and investigator notes",
        )
        try:
            timeline = investigation_service.get_case_timeline(sel["id"])
            events = timeline["events"]
            t1, t2, t3 = st.columns(3)
            with t1:
                render_kpi_card("Timeline Events", len(events), tone="neutral")
            with t2:
                render_kpi_card(
                    "Missing Data Gaps",
                    timeline["gap_count"],
                    tone="warning" if timeline["gap_count"] > 0 else "healthy",
                )
            with t3:
                render_kpi_card(
                    "Uncertain / Unconfirmed Markers",
                    timeline["uncertain_count"],
                    tone="info" if timeline["uncertain_count"] > 0 else "neutral",
                )
            fig_tl = build_case_timeline_figure(timeline, sel["id"])
            if fig_tl is not None:
                st.plotly_chart(fig_tl, use_container_width=True)
                tl_df = pd.DataFrame(
                    [
                        {
                            "timestamp": e["timestamp"].strftime("%Y-%m-%d %H:%M:%S UTC"),
                            "stage": e["stage"],
                            "source": e["source"],
                            "title": e["title"],
                            "details": e["details"],
                            "uncertain": e["is_uncertain"],
                        }
                        for e in events
                    ]
                )
                st.table(tl_df)
            else:
                render_empty_state("No timeline events found inside this incident window.")
        except InvestigationServiceError as exc:
            render_error_state(str(exc))

        st.divider()
        st.subheader("Sensor Relationship & Lagged Cross-Correlation Analysis")
        st.caption(
            "Identifies linear/rank association and temporal lead-lag patterns; correlation never proves physical causation."
        )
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
                render_empty_state(rel["warning"], title="Insufficient Correlation Sample")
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
                    )
                    apply_industrial_chart_style(
                        fig_heat,
                        title=f"{corr_method.title()} Correlation Matrix (n={rel['sample_count']})",
                        height=350,
                        xaxis_title="Sensor",
                        yaxis_title="Sensor",
                        hovermode="closest",
                        show_legend=False,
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
                    )
                    fig_lag.update_yaxes(range=[-1.05, 1.05])
                    apply_industrial_chart_style(
                        fig_lag,
                        title=f"Lagged Cross-Correlation: {sensor_a} vs {sensor_b}",
                        height=300,
                        xaxis_title="Lag Steps",
                        yaxis_title="Correlation",
                        hovermode="x",
                        show_legend=False,
                    )
                    st.plotly_chart(fig_lag, use_container_width=True)
                    if rel["peak_lag"] is not None:
                        pk = rel["peak_lag"]
                        st.caption(
                            f"Peak absolute association: {pk['correlation']} at lag {pk['lag']} "
                            f"({pk['interpretation']}, n={pk['sample_count']}). "
                            "Use physical inspection and rule hypotheses before inferring causation."
                        )
        except InvestigationServiceError as exc:
            render_error_state(str(exc))


if __name__ == "__main__":
    render_investigations_page()
