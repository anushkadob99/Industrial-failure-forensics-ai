"""Module J: Chronological Failure Event Reconstruction Timeline Page."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.ui import render_app_header
from src.services import investigation_service
from src.services.investigation_service import (
    TIMELINE_STAGES,
    InvestigationServiceError,
)


def render_event_timeline_page() -> None:
    """Render chronological incident timeline, gaps, and audited manual edits."""
    render_app_header(
        "Event Reconstruction Timeline",
        "Chronological incident sequence with explicit data gaps and audited observations",
    )

    try:
        cases = investigation_service.list_cases()
    except InvestigationServiceError as exc:
        st.error(str(exc))
        return

    if not cases:
        st.info("Open an investigation case on the Investigations page first.")
        return

    case_map = {f"#{c['id']} — {c['title']} ({c['machine_id']})": c for c in cases}
    sel_label = st.selectbox("Investigation Case", list(case_map.keys()))
    sel = case_map[sel_label]

    try:
        timeline = investigation_service.get_case_timeline(sel["id"])
    except InvestigationServiceError as exc:
        st.error(str(exc))
        return

    events = timeline["events"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Timeline Events", len(events))
    k2.metric("Missing Data Gaps", timeline["gap_count"])
    k3.metric("Uncertain / Unconfirmed Markers", timeline["uncertain_count"])

    if events:
        tl_df = pd.DataFrame(
            [
                {
                    "timestamp": e["timestamp"].strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "stage": e["stage"],
                    "source": e["source"],
                    "title": e["title"],
                    "details": e["details"],
                    "uncertain": e["is_uncertain"],
                    "audit": e["audit_info"],
                }
                for e in events
            ]
        )
        plot_df = pd.DataFrame(
            [
                {
                    "timestamp": e["timestamp"],
                    "stage": e["stage"],
                    "title": e["title"],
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
            title=f"Case #{sel['id']} — Incident Event Sequence",
        )
        fig.update_traces(marker={"size": 12})
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(tl_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Add or Edit Manual Timeline Observation")
    manual_items = [e for e in events if "evidence_id" in e]
    edit_opts = ["(Add New Observation)"] + [
        f"#{e['evidence_id']} | {e['stage']} | {e['details'][:40]}"
        for e in manual_items
    ]
    chosen = st.selectbox("Observation Action", edit_opts)
    edit_id = (
        int(chosen.split("|")[0].strip().lstrip("#"))
        if chosen != "(Add New Observation)"
        else None
    )

    default_dt = sel["incident_start"]
    default_stage = "manual_observation"
    default_desc = ""
    if edit_id is not None:
        matched = next(e for e in manual_items if e["evidence_id"] == edit_id)
        default_dt = matched["timestamp"]
        default_stage = matched["stage"]
        default_desc = matched["details"]

    with st.form("manual_timeline_form"):
        c1, c2, c3 = st.columns(3)
        ev_date = c1.date_input("Event Date", value=default_dt.date())
        ev_time = c2.time_input("Event Time (UTC)", value=default_dt.time())
        ev_stage = c3.selectbox(
            "Stage",
            list(TIMELINE_STAGES),
            index=list(TIMELINE_STAGES).index(default_stage)
            if default_stage in TIMELINE_STAGES
            else 0,
        )
        editor = st.text_input("Investigator Name (Audit Trail) *", value="investigator")
        desc = st.text_area("Observation Details *", value=default_desc)
        if st.form_submit_button("Save Timeline Observation", type="primary"):
            try:
                ts_combined = datetime.combine(ev_date, ev_time, tzinfo=UTC)
                investigation_service.add_or_update_timeline_event(
                    sel["id"],
                    event_time=ts_combined,
                    stage=ev_stage,
                    description=desc,
                    edited_by=editor,
                    existing_evidence_id=edit_id,
                )
                st.success("Saved audited timeline observation.")
                st.rerun()
            except InvestigationServiceError as exc:
                st.error(str(exc))


if __name__ == "__main__":
    render_event_timeline_page()
