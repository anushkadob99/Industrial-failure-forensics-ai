"""Main Streamlit application entrypoint for Industrial Failure Forensics AI."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import streamlit as st

# Ensure repository root is importable when launched via `streamlit run dashboard/app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dashboard.pages.anomaly_analysis import render_anomaly_analysis_page
from dashboard.pages.data_upload import render_data_upload_page
from dashboard.pages.event_timeline import render_event_timeline_page
from dashboard.pages.explainability import render_explainability_page
from dashboard.pages.investigations import render_investigations_page
from dashboard.pages.live_monitoring import render_live_monitoring_page
from dashboard.pages.machines import render_machines_page
from dashboard.pages.maintenance_history import render_maintenance_history_page
from dashboard.pages.model_evaluation import render_model_evaluation_page
from dashboard.pages.monitoring import render_monitoring_page
from dashboard.pages.overview import render_overview_page
from dashboard.pages.recommendations import render_recommendations_page
from dashboard.pages.reports import render_reports_page
from dashboard.pages.rul_prediction import render_rul_prediction_page
from dashboard.pages.settings import render_settings_page
from dashboard.pages.what_if import render_what_if_page
from dashboard.pages.work_orders import render_work_orders_page
from src import __version__
from src.config import APP_TITLE
from src.services import auth_service, monitoring_service
from src.services.auth_service import AuthServiceError
from src.services.monitoring_service import MonitoringServiceError

_STARTUP_LOCK = threading.RLock()


def main() -> None:
    """Configure Streamlit navigation and initialize application database."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=":wrench:",
        layout="wide",
    )

    try:
        auto_seed = os.getenv("AUTO_SEED_DEMO", "").strip().lower() in {"1", "true", "yes"}
        with _STARTUP_LOCK:
            ready_fn = getattr(monitoring_service, "ensure_database_ready", None)
            if ready_fn is not None:
                ready_fn(auto_seed=auto_seed)
            else:
                monitoring_service.ensure_database_initialized()
                if auto_seed and monitoring_service.get_fleet_overview()["total_machines"] == 0:
                    monitoring_service.seed_synthetic_demo_dataset()
            auth_service.bootstrap_configured_users()
    except (MonitoringServiceError, AuthServiceError) as exc:
        st.error(f"Database initialization error: {exc}")
        return

    if "auth_user" not in st.session_state:
        st.session_state["auth_user"] = auth_service.default_viewer_session()

    st.sidebar.header(APP_TITLE)
    st.sidebar.caption(f"Post-Event Failure Forensics Prototype v{__version__}")
    st.sidebar.caption(
        "Storage Note: Local SQLite resets on ephemeral cloud container restarts."
    )

    active_user = st.session_state["auth_user"]
    role_key = str(active_user.get("role") or "viewer")
    role_name = auth_service.ROLE_DISPLAY_NAMES.get(role_key, role_key)
    st.sidebar.markdown(
        f"**Session:** `{active_user.get('username', 'demo_viewer')}` ({role_name})"
    )
    if active_user.get("authenticated"):
        if st.sidebar.button("Sign Out", key="sidebar_sign_out"):
            st.session_state["auth_user"] = auth_service.default_viewer_session()
            st.rerun()
    else:
        with (
            st.sidebar.expander("Sign In (RBAC Access)", expanded=False),
            st.form("sidebar_login_form"),
        ):
            u_in = st.text_input("Username")
            p_in = st.text_input("Password", type="password")
            if st.form_submit_button("Sign In"):
                try:
                    st.session_state["auth_user"] = auth_service.authenticate_user(
                        u_in, p_in
                    )
                    st.rerun()
                except AuthServiceError as exc:
                    st.error(str(exc))

    if auth_service.is_auth_required() and not st.session_state["auth_user"].get("authenticated"):
        st.title(APP_TITLE)
        st.warning(
            "Authenticated access mode (`REQUIRE_AUTH=true`) is active. "
            "Sign in via the sidebar or below using configured credentials."
        )
        with st.form("gate_login_form"):
            g_user = st.text_input("Username", key="gate_user")
            g_pass = st.text_input("Password", type="password", key="gate_pass")
            if st.form_submit_button("Sign In", type="primary"):
                try:
                    st.session_state["auth_user"] = auth_service.authenticate_user(
                        g_user, g_pass
                    )
                    st.rerun()
                except AuthServiceError as exc:
                    st.error(str(exc))
        return

    pages = [
        st.Page(render_overview_page, title="Fleet Overview", default=True),
        st.Page(render_machines_page, title="Machine Registry"),
        st.Page(render_data_upload_page, title="CSV Upload & Preview"),
        st.Page(render_monitoring_page, title="Sensor Monitoring"),
        st.Page(render_live_monitoring_page, title="Live Monitoring"),
        st.Page(render_anomaly_analysis_page, title="Anomaly Detection"),
        st.Page(render_investigations_page, title="Investigations"),
        st.Page(render_event_timeline_page, title="Event Timeline"),
        st.Page(render_what_if_page, title="What-If Simulator"),
        st.Page(render_explainability_page, title="Explainability"),
        st.Page(render_maintenance_history_page, title="Maintenance History"),
        st.Page(render_recommendations_page, title="Maintenance Recommendations"),
        st.Page(render_rul_prediction_page, title="Remaining Useful Life Prediction"),
        st.Page(render_model_evaluation_page, title="Model Evaluation"),
        st.Page(render_work_orders_page, title="Maintenance Work Orders"),
        st.Page(render_reports_page, title="Reports & Exports"),
        st.Page(render_settings_page, title="Settings & Help"),
    ]
    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
