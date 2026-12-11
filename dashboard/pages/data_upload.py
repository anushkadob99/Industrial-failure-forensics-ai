"""Module C: CSV Upload, Column Mapping, Preview, and Confirmation Page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.ui import render_app_header
from src.config import REQUIRED_CSV_COLUMNS, SENSOR_COLUMNS
from src.services import csv_import_service
from src.services.csv_import_service import CsvImportServiceError


def render_data_upload_page() -> None:
    """Render the CSV upload, preview, and import confirmation workflow."""
    render_app_header(
        "CSV Sensor Data Upload",
        "Validate schema, inspect flagged rows, and confirm import before saving",
    )

    uploaded = st.file_uploader("Upload sensor log (.csv)", type=["csv"])
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        try:
            raw_df = csv_import_service.parse_csv_bytes(raw_bytes)
        except CsvImportServiceError as exc:
            st.error(str(exc))
            return

        source_cols = [str(c).strip() for c in raw_df.columns]
        column_mapping: dict[str, str] = {}
        with st.expander("Optional Column Mapping", expanded=False):
            st.caption(
                "Map custom CSV column headers to the required project contract "
                "when source headers differ."
            )
            target_fields = list(REQUIRED_CSV_COLUMNS) + list(SENSOR_COLUMNS)
            options = ["(Keep / Not Mapped)"] + source_cols
            for target in target_fields:
                default_idx = options.index(target) if target in options else 0
                choice = st.selectbox(
                    f"Map column to `{target}`",
                    options,
                    index=default_idx,
                    key=f"map_{target}",
                )
                if choice != "(Keep / Not Mapped)" and choice != target:
                    column_mapping[choice] = target

        try:
            preview = csv_import_service.preview_csv_import(
                raw_bytes,
                filename=uploaded.name,
                column_mapping=column_mapping or None,
            )
        except CsvImportServiceError as exc:
            st.error(str(exc))
            return

        validation = preview["validation"]
        if not validation.is_valid_schema:
            for err in validation.schema_errors:
                st.error(err)
            return

        if preview["is_duplicate_file"]:
            st.error(
                f"Duplicate file detected: SHA-256 checksum matches existing Import "
                f"#{preview['duplicate_import_id']}. Re-importing identical files is blocked."
            )
        else:
            st.success(
                "Preview generated (no database records written yet). "
                f"Mapped overrides: `{len(column_mapping)}`."
            )

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Rows", preview["total_rows"])
        c2.metric("Accepted Rows", preview["accepted_rows"])
        c3.metric("Flagged Rows", preview["flagged_rows"])
        c4.metric("Rejected Rows", preview["rejected_rows"])
        c5.metric("Duplicate Keys", preview["duplicate_rows"])

        register_missing = False
        if preview["unregistered_machines"]:
            st.warning(
                "Unregistered `machine_id` values found: "
                + ", ".join(preview["unregistered_machines"])
            )
            register_missing = st.checkbox(
                "Auto-register missing machines with illustrative default thresholds",
                value=True,
            )

        st.subheader("Validation Preview (First 50 Rows)")
        st.dataframe(preview["preview_df"], use_container_width=True, hide_index=True)

        if preview["row_issues"]:
            with st.expander(
                f"Row-Level Flags & Rejections ({len(preview['row_issues'])})",
                expanded=True,
            ):
                st.dataframe(
                    pd.DataFrame(preview["row_issues"]),
                    use_container_width=True,
                    hide_index=True,
                )

        if st.button("Confirm & Import to Database", type="primary"):
            try:
                summary = csv_import_service.confirm_csv_import(
                    raw_bytes,
                    filename=uploaded.name,
                    column_mapping=column_mapping or None,
                    register_missing_machines=register_missing,
                )
                st.success(
                    f"Imported {summary['inserted_rows']} rows from `{summary['filename']}` "
                    f"(Import #{summary['import_id']}, Flagged: {summary['flagged_rows']}, "
                    f"Rejected: {summary['rejected_rows']}, "
                    f"Duplicates skipped: {summary['duplicate_rows_skipped']})."
                )
            except CsvImportServiceError as exc:
                st.error(str(exc))
    else:
        st.info(
            "Select a CSV file above to inspect schema, timestamps, and quality flags. "
            "You can test with `docs/sample_sensor_data.csv`."
        )

    st.subheader("Recent Import History")
    try:
        history = csv_import_service.get_import_history()
        if history:
            st.dataframe(
                pd.DataFrame(history), use_container_width=True, hide_index=True
            )
        else:
            st.caption("No CSV or synthetic imports recorded yet.")
    except CsvImportServiceError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    render_data_upload_page()
