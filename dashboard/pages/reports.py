"""Module N: Investigation PDF and CSV Report Export Page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.ui import render_app_header
from src.services import investigation_service, report_service
from src.services.investigation_service import InvestigationServiceError
from src.services.report_service import ReportServiceError


def render_reports_page() -> None:
    """Render PDF & CSV export generation controls and persisted report history."""
    render_app_header(
        "Investigation Reports & Exports",
        "Generate auditable ReportLab PDF investigation packages and CSV evidence logs",
    )

    try:
        cases = investigation_service.list_cases()
    except InvestigationServiceError as exc:
        st.error(str(exc))
        return

    if not cases:
        st.info(
            "No investigation cases exist yet. Create a case on the Failure Investigations "
            "page before generating PDF or CSV packages."
        )
        return

    case_map = {f"#{c['id']} — {c['title']} ({c['machine_id']})": c for c in cases}
    selected_label = st.selectbox("Select Investigation Case", list(case_map.keys()))
    sel = case_map[selected_label]

    st.caption(
        f"Status: `{sel['status']}` | Window: `{sel['incident_start'].strftime('%Y-%m-%d %H:%M UTC')}` "
        f"to `{sel['incident_end'].strftime('%Y-%m-%d %H:%M UTC')}` | "
        f"Reviewer: `{sel['reviewed_by'] or 'Unreviewed'}`"
    )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Generate PDF Investigation Report", type="primary"):
            try:
                out = report_service.export_investigation_pdf(sel["id"])
                st.session_state[f"pdf_report_{sel['id']}"] = out
                st.success(
                    f"Generated `{out['file_name']}` (Report #{out['report_id']}, "
                    f"{len(out['pdf_bytes']):,} bytes)."
                )
            except ReportServiceError as exc:
                st.error(str(exc))

        pdf_state = st.session_state.get(f"pdf_report_{sel['id']}")
        if pdf_state is not None:
            st.download_button(
                label=f"Download {pdf_state['file_name']}",
                data=pdf_state["pdf_bytes"],
                file_name=pdf_state["file_name"],
                mime="application/pdf",
            )

    with c2:
        if st.button("Generate CSV Evidence Export"):
            try:
                out = report_service.export_evidence_csv(sel["id"])
                st.session_state[f"csv_report_{sel['id']}"] = out
                st.success(
                    f"Generated `{out['file_name']}` ({out['row_count']} evidence rows)."
                )
            except ReportServiceError as exc:
                st.error(str(exc))

        csv_state = st.session_state.get(f"csv_report_{sel['id']}")
        if csv_state is not None:
            st.download_button(
                label=f"Download {csv_state['file_name']}",
                data=csv_state["csv_bytes"],
                file_name=csv_state["file_name"],
                mime="text/csv",
            )

    st.divider()
    st.subheader("Generated Report History (SQLite Audit Log)")
    try:
        history = report_service.list_case_reports(sel["id"])
    except ReportServiceError as exc:
        st.error(str(exc))
        return

    if not history:
        st.caption("No reports generated for this case yet.")
    else:
        hist_df = pd.DataFrame(
            [
                {
                    "report_id": h["id"],
                    "type": h["report_type"].upper(),
                    "version": h["report_version"],
                    "generated_at": h["generated_at"].strftime("%Y-%m-%d %H:%M UTC"),
                    "file_path": h["file_path"],
                }
                for h in history
            ]
        )
        st.dataframe(hist_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render_reports_page()
