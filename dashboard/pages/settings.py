"""Module O: Threshold Configuration, Demo Reset, and Prototype Limitations Page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.ui import render_app_header, render_empty_state, render_error_state
from src import __version__ as APP_VERSION
from src.config import (
    CLASSIFIER_UNCERTAIN_THRESHOLD,
    ILLUSTRATIVE_SENSOR_RANGES,
    LIVE_MAX_AGE_MINUTES,
    RECENT_MAX_AGE_HOURS,
    SENSOR_COLUMNS,
)
from src.services import audit_service, auth_service, monitoring_service
from src.services.audit_service import AuditServiceError
from src.services.auth_service import (
    VALID_ROLES,
    AuthorizationError,
    AuthServiceError,
    default_viewer_session,
)
from src.services.monitoring_service import MonitoringServiceError


def render_settings_page() -> None:
    """Render sensor threshold controls, demo-data reset, and limitations disclosure."""
    render_app_header(
        "Settings, Thresholds & Help",
        "Manage machine illustrative bounds, demo environment reset, and prototype limits",
    )

    st.subheader("1. Per-Machine Illustrative Threshold Bounds")
    st.caption(
        "Default bounds are illustrative educational values — configure machine-specific "
        "limits here before running threshold checks or root-cause rules."
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=False)
    except MonitoringServiceError as exc:
        st.error(str(exc))
        machines = []

    if not machines:
        st.info("No registered machines found yet. Seed synthetic demo data below or add a machine.")
    else:
        m_map = {f"{m['machine_id']} — {m['name']}": m for m in machines}
        chosen = st.selectbox("Select Machine to Configure", list(m_map.keys()))
        mach = m_map[chosen]
        cfg = dict(mach.get("sensor_config") or {})

        with st.form("threshold_config_form"):
            updated_cfg: dict[str, dict[str, float | str | None]] = {}
            for s_col in SENSOR_COLUMNS:
                spec = ILLUSTRATIVE_SENSOR_RANGES[s_col]
                entry = cfg.get(s_col, {}) if isinstance(cfg.get(s_col), dict) else {}
                c1, c2, c3 = st.columns([1.4, 1.3, 1.3])
                c1.markdown(f"**{s_col}** (`{entry.get('unit', spec.unit)}`)")
                w_low_raw = c2.text_input(
                    f"Warn Low ({s_col})",
                    value="" if entry.get("warn_low") is None else str(entry["warn_low"]),
                    key=f"low_{mach['machine_id']}_{s_col}",
                )
                w_high_raw = c3.text_input(
                    f"Warn High ({s_col})",
                    value="" if entry.get("warn_high") is None else str(entry["warn_high"]),
                    key=f"high_{mach['machine_id']}_{s_col}",
                )
                try:
                    w_low = float(w_low_raw.strip()) if w_low_raw.strip() else None
                    w_high = float(w_high_raw.strip()) if w_high_raw.strip() else None
                except ValueError:
                    w_low = entry.get("warn_low", spec.warn_low)
                    w_high = entry.get("warn_high", spec.warn_high)
                updated_cfg[s_col] = {
                    "unit": str(entry.get("unit", spec.unit)),
                    "warn_low": w_low,
                    "warn_high": w_high,
                }

            if st.form_submit_button("Save Machine Thresholds", type="primary"):
                try:
                    monitoring_service.update_registered_machine(
                        mach["machine_id"], sensor_config_json=updated_cfg
                    )
                    st.success(f"Updated thresholds for `{mach['machine_id']}`.")
                except MonitoringServiceError as exc:
                    st.error(str(exc))

    st.divider()
    st.subheader("2. Demo Database Management")
    st.warning(
        "Resetting clears all stored machines, readings, anomalies, investigations, and report logs "
        "in the active SQLite database before re-seeding the synthetic 4-machine demo dataset."
    )
    confirm_reset = st.checkbox("Confirm clearing active SQLite data and re-seeding demo dataset")
    if st.button("Reset & Re-Seed Synthetic Demo Database", disabled=not confirm_reset):
        try:
            res = monitoring_service.reset_demo_database(reseed=True)
            st.success(
                f"Reset complete: seeded {res.get('machines_created', 0)} machines and "
                f"{res.get('readings_inserted', 0)} synthetic readings."
            )
            st.rerun()
        except MonitoringServiceError as exc:
            st.error(str(exc))

    st.divider()
    st.subheader("3. Active Configuration & Prototype Limitations")
    st.markdown(
        f"""
- **Application Version:** `{APP_VERSION}`
- **Classifier Uncertainty Threshold:** `{CLASSIFIER_UNCERTAIN_THRESHOLD:.2f}` (predictions below threshold become `uncertain`)
- **Freshness Windows:** Live `<= {LIVE_MAX_AGE_MINUTES} min`, Recent `<= {RECENT_MAX_AGE_HOURS} hours`, otherwise Historical / Stale
- **Known Prototype Limitations:**
  - Ships with reproducible synthetic time-series data unless real CSV telemetry is uploaded; ML metrics on synthetic data do not establish real industrial diagnostic performance.
  - Statistical correlations, lags, Isolation Forest anomaly scores, and rule scores never prove physical root cause without engineering sign-off.
  - Local SQLite storage on ephemeral cloud hosts resets across container restarts unless backed by an external database adapter.
        """
    )

    st.divider()
    st.subheader("4. Role-Based Access Control (User Management)")
    actor = st.session_state.get("auth_user") or default_viewer_session()
    st.caption(
        f"Current Session: `{actor.get('username', 'demo_viewer')}` | "
        f"Role: `{actor.get('role', 'viewer')}` | "
        f"Auth Enforcement (`REQUIRE_AUTH`): `{auth_service.is_auth_required()}`"
    )
    if not auth_service.has_permission(actor.get("role"), "manage_users"):
        st.info("Administrator login required to manage user accounts or view security audit logs.")
    else:
        try:
            users = auth_service.list_user_accounts(actor_user=actor)
            if users:
                st.dataframe(pd.DataFrame(users), use_container_width=True, hide_index=True)
        except (AuthServiceError, AuthorizationError) as exc:
            render_error_state(str(exc), title="Unable to Load Users")

        with st.form("admin_create_user_form"):
            u1, u2 = st.columns(2)
            with u1:
                new_uname = st.text_input("Username")
                new_dname = st.text_input("Display Name")
            with u2:
                new_role = st.selectbox("Role", list(VALID_ROLES))
                new_pw = st.text_input("Initial Password (>= 6 chars)", type="password")
            if st.form_submit_button("Create User Account", type="primary"):
                try:
                    created = auth_service.create_user_account(
                        username=new_uname,
                        display_name=new_dname,
                        role=new_role,
                        password=new_pw,
                        actor_user=actor,
                    )
                    st.success(f"Created account `{created['username']}` (`{created['role']}`).")
                    st.rerun()
                except (AuthServiceError, AuthorizationError) as exc:
                    render_error_state(str(exc), title="User Creation Failed")

        st.divider()
        st.subheader("5. Security & Operational Audit Logs")
        try:
            logs = audit_service.list_audit_events(actor_user=actor, limit=150)
            if logs:
                st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
            else:
                render_empty_state("No audit events recorded yet.", title="Audit Log Empty")
        except (AuditServiceError, PermissionError) as exc:
            render_error_state(str(exc), title="Audit Log Access Failed")


if __name__ == "__main__":
    render_settings_page()
