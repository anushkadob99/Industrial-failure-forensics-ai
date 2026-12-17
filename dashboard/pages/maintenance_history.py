"""Phase 5: Unified Machine Maintenance History Explorer & CSV Export Page."""

from __future__ import annotations

import pandas as pd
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
)
from src.services import monitoring_service, work_order_service
from src.services.monitoring_service import MonitoringServiceError
from src.services.work_order_service import WorkOrderServiceError

_RECORD_TYPES = (
    "All",
    "Maintenance Action",
    "Work Order",
    "Investigation",
    "Anomaly",
)


def _plot_history_breakdown(records: list[dict]) -> go.Figure:
    """Plot maintenance history activity counts by machine and record type."""
    df = pd.DataFrame(records)
    machines = sorted(df["machine_id"].unique().tolist())
    types = ["Maintenance Action", "Work Order", "Investigation", "Anomaly"]
    fig = go.Figure()
    for idx, rtype in enumerate(types):
        counts = [
            int(((df["machine_id"] == m) & (df["record_type"] == rtype)).sum())
            for m in machines
        ]
        fig.add_trace(
            go.Bar(
                name=rtype,
                x=machines,
                y=counts,
                marker_color=INDUSTRIAL_CHART_COLORS[idx % len(INDUSTRIAL_CHART_COLORS)],
            )
        )
    fig.update_layout(barmode="stack")
    apply_industrial_chart_style(
        fig,
        title="Machine-Wise Maintenance, Work Order & Forensics Activity",
        height=310,
        xaxis_title="Machine ID",
        yaxis_title="Record Count",
        hovermode="x unified",
    )
    return fig


def render_maintenance_history_page() -> None:
    """Render searchable unified Maintenance History across actions, work orders, cases, and anomalies."""
    render_app_header(
        "Maintenance History",
        "Machine-wise maintenance actions, completed work orders, investigation cases, and flagged anomalies",
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=False)
    except MonitoringServiceError as exc:
        render_error_state(str(exc), title="Unable to Load Machines")
        return

    machine_ids = [m["machine_id"] for m in machines]

    render_section_heading(
        "1. Search & Filter Maintenance Records",
        "Combine records across maintenance logs, work orders, investigations, and anomaly history.",
    )
    c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
    with c1:
        selected_machine = st.selectbox("Filter by Machine", ["ALL", *machine_ids])
    with c2:
        selected_type = st.selectbox("Record Type", list(_RECORD_TYPES))
    with c3:
        search_query = st.text_input(
            "Keyword Search",
            placeholder="Search action, technician, symptom, WO/case ID...",
        )

    try:
        records = work_order_service.get_unified_maintenance_history(
            machine_id=None if selected_machine == "ALL" else selected_machine,
            record_type=selected_type,
            search_query=search_query,
        )
    except WorkOrderServiceError as exc:
        render_error_state(str(exc), title="Failed to Query Maintenance History")
        return

    maint_cnt = sum(1 for r in records if r["record_type"] == "Maintenance Action")
    wo_cnt = sum(1 for r in records if r["record_type"] == "Work Order")
    inv_cnt = sum(1 for r in records if r["record_type"] == "Investigation")
    anom_cnt = sum(1 for r in records if r["record_type"] == "Anomaly")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Maintenance Actions", maint_cnt, tone="healthy")
    with k2:
        render_kpi_card("Work Orders", wo_cnt, tone="low")
    with k3:
        render_kpi_card("Investigations", inv_cnt, tone="neutral")
    with k4:
        render_kpi_card("Flagged Anomalies", anom_cnt, tone="warning" if anom_cnt > 0 else "healthy")

    if not records:
        render_empty_state(
            "No maintenance history entries match the active filters.",
            title="No Records Found",
            suggestion="Seed demo data, complete a work order, or relax the search filters above.",
        )
        return

    st.plotly_chart(_plot_history_breakdown(records), use_container_width=True)

    render_section_heading(
        "2. Chronological Maintenance & Event Log",
        f"Showing {len(records)} matching record(s) newest first.",
    )
    table_df = pd.DataFrame(
        [
            {
                "date": r["date"],
                "machine_id": r["machine_id"],
                "record_type": r["record_type"],
                "record_id": r["record_id"],
                "title_or_action": r["title_or_action"],
                "status": r["status"],
                "details": r["details"],
            }
            for r in records
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    csv_bytes = table_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Export Filtered History (CSV)",
        data=csv_bytes,
        file_name="maintenance_history_export.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    render_maintenance_history_page()
