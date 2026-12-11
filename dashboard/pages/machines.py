"""Module B: Machine Registry CRUD & Illustrative Threshold Configuration."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.ui import render_app_header
from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS
from src.data.synthetic_generator import default_sensor_config
from src.services import monitoring_service
from src.services.monitoring_service import MonitoringServiceError


def render_machines_page() -> None:
    """Render Machine Registry listing, creation, editing, and archiving."""
    render_app_header(
        "Machine Registry",
        "Register machines, configure units, and set illustrative sensor thresholds",
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=False)
    except MonitoringServiceError as exc:
        st.error(str(exc))
        return

    st.subheader("Registered Machines")
    if machines:
        table_df = pd.DataFrame(
            [
                {
                    "machine_id": m["machine_id"],
                    "name": m["name"],
                    "machine_type": m["machine_type"],
                    "location": m["location"] or "-",
                    "status": "Enabled" if m["enabled"] else "Archived",
                    "installation_date": m["installation_date"] or "-",
                }
                for m in machines
            ]
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)
    else:
        st.info("No machines registered yet. Add a machine below or load demo data.")

    st.divider()
    tab_create, tab_edit = st.tabs(["Register New Machine", "Edit / Archive Machine"])

    with tab_create, st.form("register_machine_form"):
        c1, c2 = st.columns(2)
        new_id = c1.text_input("Machine ID *", placeholder="e.g., M-105")
        new_name = c2.text_input("Machine Name *", placeholder="e.g., Cooling Fan 2")
        c3, c4 = st.columns(2)
        new_type = c3.text_input("Machine Type *", placeholder="e.g., Centrifugal Fan")
        new_loc = c4.text_input("Location / Line", placeholder="e.g., Line A")
        install_dt = st.date_input("Installation Date", value=date(2026, 1, 15))
        new_notes = st.text_area("Notes", placeholder="Optional machine notes")
        st.caption(
            "Illustrative warning thresholds below are customizable defaults "
            "(not universal industrial standards)."
        )
        cfg: dict[str, Any] = default_sensor_config()
        t_cols = st.columns(3)
        for idx, sensor in enumerate(SENSOR_COLUMNS):
            spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
            default_warn = spec.warn_high if spec.warn_high is not None else 0.0
            val = t_cols[idx % 3].number_input(
                f"{sensor.title()} warn_high ({spec.unit})",
                value=float(default_warn),
                key=f"new_warn_{sensor}",
            )
            cfg[sensor]["warn_high"] = float(val)

        submitted = st.form_submit_button("Register Machine", type="primary")
        if submitted:
            try:
                created = monitoring_service.register_machine(
                    machine_id=new_id,
                    name=new_name,
                    machine_type=new_type,
                    location=new_loc,
                    installation_date=install_dt,
                    sensor_config_json=cfg,
                    notes=new_notes,
                )
                st.success(f"Registered `{created['machine_id']}` ({created['name']}).")
                st.rerun()
            except MonitoringServiceError as exc:
                st.error(str(exc))

    with tab_edit:
        if not machines:
            st.caption("Register a machine first to edit or archive it.")
            return
        machine_map = {m["machine_id"]: m for m in machines}
        selected_id = st.selectbox(
            "Select Machine to Edit", list(machine_map.keys()), key="edit_machine_sel"
        )
        current = machine_map[selected_id]
        with st.form("edit_machine_form"):
            ec1, ec2 = st.columns(2)
            edit_name = ec1.text_input("Machine Name *", value=current["name"])
            edit_type = ec2.text_input("Machine Type *", value=current["machine_type"])
            ec3, ec4 = st.columns(2)
            edit_loc = ec3.text_input("Location / Line", value=current["location"])
            edit_enabled = ec4.checkbox("Enabled (uncheck to archive)", value=current["enabled"])
            edit_notes = st.text_area("Notes", value=current["notes"])

            edit_cfg = dict(current["sensor_config"])
            et_cols = st.columns(3)
            for idx, sensor in enumerate(SENSOR_COLUMNS):
                spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
                cur_entry = dict(edit_cfg.get(sensor, {}))
                cur_warn = cur_entry.get("warn_high")
                val = et_cols[idx % 3].number_input(
                    f"{sensor.title()} warn_high ({spec.unit})",
                    value=float(cur_warn if cur_warn is not None else 0.0),
                    key=f"edit_warn_{selected_id}_{sensor}",
                )
                cur_entry["warn_high"] = float(val)
                edit_cfg[sensor] = cur_entry

            if st.form_submit_button("Save Machine Changes", type="primary"):
                try:
                    updated = monitoring_service.update_registered_machine(
                        selected_id,
                        name=edit_name,
                        machine_type=edit_type,
                        location=edit_loc,
                        sensor_config_json=edit_cfg,
                        notes=edit_notes,
                        enabled=edit_enabled,
                    )
                    status_lbl = "Enabled" if updated["enabled"] else "Archived"
                    st.success(f"Updated `{updated['machine_id']}` ({status_lbl}).")
                    st.rerun()
                except MonitoringServiceError as exc:
                    st.error(str(exc))


if __name__ == "__main__":
    render_machines_page()
