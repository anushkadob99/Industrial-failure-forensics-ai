"""Phase 5: Maintenance Work Orders Dashboard Page with RBAC & Status Transitions."""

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
)
from src.forensics.recommendations import VALID_PRIORITY_LEVELS
from src.services import (
    investigation_service,
    monitoring_service,
    recommendation_service,
    work_order_service,
)
from src.services.auth_service import (
    ROLE_DISPLAY_NAMES,
    AuthorizationError,
    default_viewer_session,
    has_permission,
)
from src.services.investigation_service import InvestigationServiceError
from src.services.monitoring_service import MonitoringServiceError
from src.services.recommendation_service import RecommendationServiceError
from src.services.work_order_service import (
    WORK_ORDER_STATUSES,
    WorkOrderServiceError,
)


def _current_actor() -> dict:
    """Return active session user (defaults to read-only Demo Viewer)."""
    user = st.session_state.get("auth_user")
    return user if isinstance(user, dict) else default_viewer_session()


def _status_chart(work_orders: list[dict]) -> go.Figure:
    """Plot work order distribution across lifecycle statuses."""
    counts = {s: 0 for s in WORK_ORDER_STATUSES}
    for wo in work_orders:
        counts[wo["status"]] = counts.get(wo["status"], 0) + 1
    colors = ["#475569", "#1D4ED8", "#B45309", "#0D9488", "#15803D"]
    fig = go.Figure(
        data=go.Bar(
            x=list(counts.keys()),
            y=list(counts.values()),
            marker_color=colors,
            text=list(counts.values()),
            textposition="auto",
        )
    )
    apply_industrial_chart_style(
        fig,
        title="Work Orders by Lifecycle Status",
        height=290,
        xaxis_title="Status",
        yaxis_title="Work Order Count",
        hovermode="x",
        show_legend=False,
    )
    return fig


def render_work_orders_page() -> None:
    """Render Maintenance Work Orders list, creation/assignment, and technician execution."""
    render_app_header(
        "Maintenance Work Orders",
        "Structured maintenance execution lifecycle: Open -> Assigned -> In Progress -> Completed -> Verified",
    )

    actor = _current_actor()
    role = str(actor.get("role") or "viewer")
    role_label = ROLE_DISPLAY_NAMES.get(role, role)
    can_assign = has_permission(role, "assign_work_orders")
    can_execute = has_permission(role, "update_assigned_tasks")
    can_verify = has_permission(role, "verify_work_order")

    st.markdown(
        format_status_badge_html("healthy" if actor.get("authenticated") else "neutral", prefix="Session")
        + f" Active user: `{actor.get('username', 'demo_viewer')}` | Role: **{role_label}**",
        unsafe_allow_html=True,
    )

    try:
        machines = monitoring_service.list_registered_machines(enabled_only=True)
    except MonitoringServiceError as exc:
        render_error_state(str(exc), title="Unable to Load Machines")
        return

    machine_ids = [m["machine_id"] for m in machines]

    render_section_heading(
        "1. Work Order Filters & Summary",
        "Filter tasks by machine, lifecycle status, priority, or technician assignee.",
    )
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        f_machine = st.selectbox("Machine", ["ALL", *machine_ids])
    with f2:
        f_status = st.selectbox("Status", ["ALL", *WORK_ORDER_STATUSES])
    with f3:
        f_priority = st.selectbox("Priority", ["ALL", *VALID_PRIORITY_LEVELS])
    with f4:
        f_assignee = st.text_input("Assigned Technician", placeholder="Filter by exact name...")

    try:
        orders = work_order_service.list_work_orders(
            machine_id=None if f_machine == "ALL" else f_machine,
            status=None if f_status == "ALL" else f_status,
            priority=None if f_priority == "ALL" else f_priority,
            assigned_to=f_assignee.strip() or None,
        )
    except WorkOrderServiceError as exc:
        render_error_state(str(exc), title="Failed to Load Work Orders")
        return

    open_cnt = sum(1 for o in orders if o["status"] in {"Open", "Assigned"})
    prog_cnt = sum(1 for o in orders if o["status"] == "In Progress")
    done_cnt = sum(1 for o in orders if o["status"] in {"Completed", "Verified"})

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Listed Work Orders", len(orders), tone="neutral")
    with k2:
        render_kpi_card("Open / Assigned", open_cnt, tone="warning" if open_cnt > 0 else "healthy")
    with k3:
        render_kpi_card("In Progress", prog_cnt, tone="low")
    with k4:
        render_kpi_card("Completed / Verified", done_cnt, tone="healthy")

    if orders:
        st.plotly_chart(_status_chart(orders), use_container_width=True)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "id": o["id"],
                        "machine_id": o["machine_id"],
                        "title": o["title"],
                        "priority": o["priority"],
                        "status": o["status"],
                        "assigned_to": o["assigned_to"] or "-",
                        "investigation_id": o["investigation_id"],
                        "recommendation_id": o["recommendation_id"],
                        "created_at": o["created_at_str"],
                    }
                    for o in orders
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        render_empty_state(
            "No work orders match the active filters.",
            title="No Work Orders",
            suggestion="Engineers or Administrators can create a new work order below.",
        )

    render_section_heading(
        "2. Create & Assign Maintenance Work Order",
        "Restricted by RBAC to Maintenance Engineer or Administrator roles.",
    )
    if not machine_ids:
        render_empty_state("Register or seed a machine before creating work orders.", title="No Machines")
    elif not can_assign:
        st.info(
            "Read-only RBAC protection active: sign in via the sidebar as a **Maintenance Engineer** "
            "or **Administrator** to create or assign work orders."
        )
    else:
        try:
            cases = investigation_service.list_cases()
        except InvestigationServiceError:
            cases = []
        try:
            recs = recommendation_service.list_recommendations()
        except RecommendationServiceError:
            recs = []

        with st.form("create_work_order_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                wo_machine = st.selectbox("Target Machine", machine_ids)
                wo_priority = st.selectbox("Priority", list(VALID_PRIORITY_LEVELS), index=1)
            with c2:
                wo_title = st.text_input("Task Title", placeholder="e.g., Inspect coolant pump bearing housing")
                wo_assignee = st.text_input("Assign Technician (optional)", placeholder="e.g., tech_ramesh")
            with c3:
                case_opts: list[int | None] = [None] + [c["id"] for c in cases]
                wo_case = st.selectbox(
                    "Link Investigation (optional)",
                    options=case_opts,
                    format_func=lambda cid: "None" if cid is None else f"Case #{cid}",
                )
                rec_opts: list[int | None] = [None] + [r["id"] for r in recs]
                wo_rec = st.selectbox(
                    "Link Recommendation (optional)",
                    options=rec_opts,
                    format_func=lambda rid: "None" if rid is None else f"Recommendation #{rid}",
                )
            wo_desc = st.text_area("Scope & LOTO Requirements", height=75)
            if st.form_submit_button("Create Work Order", type="primary"):
                try:
                    created = work_order_service.create_work_order(
                        machine_id=wo_machine,
                        title=wo_title,
                        description=wo_desc,
                        priority=wo_priority,
                        assigned_to=wo_assignee or None,
                        investigation_id=wo_case,
                        recommendation_id=wo_rec,
                        actor_user=actor,
                    )
                    st.success(f"Created Work Order #{created['id']} (`{created['status']}`).")
                    st.rerun()
                except (WorkOrderServiceError, AuthorizationError) as exc:
                    render_error_state(str(exc), title="Work Order Creation Failed")

    if orders:
        render_section_heading(
            "3. Update Assignment, Technician Execution & Engineer Verification",
            "Enforces valid state transitions and role-based separation of duties.",
        )
        wo_map = {f"WO #{o['id']} — {o['machine_id']} — {o['title']} [{o['status']}]": o for o in orders}
        chosen_label = st.selectbox("Select Work Order to Manage", list(wo_map.keys()))
        sel = wo_map[chosen_label]

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**A. Assignment (Engineer / Admin)**")
            if not can_assign:
                st.caption("Sign in as Maintenance Engineer or Administrator to assign technicians.")
            else:
                with st.form(f"assign_wo_{sel['id']}"):
                    new_tech = st.text_input("Technician Name", value=sel["assigned_to"])
                    new_prio = st.selectbox(
                        "Priority Level",
                        list(VALID_PRIORITY_LEVELS),
                        index=list(VALID_PRIORITY_LEVELS).index(sel["priority"])
                        if sel["priority"] in VALID_PRIORITY_LEVELS
                        else 1,
                    )
                    if st.form_submit_button("Assign / Update Priority"):
                        try:
                            work_order_service.assign_work_order(
                                sel["id"],
                                assigned_to=new_tech,
                                priority=new_prio,
                                actor_user=actor,
                            )
                            st.success(f"Assigned WO #{sel['id']} to `{new_tech}`.")
                            st.rerun()
                        except (WorkOrderServiceError, AuthorizationError) as exc:
                            render_error_state(str(exc), title="Assignment Failed")

        with col_b:
            st.markdown("**B. Field Execution & Completion (Technician / Admin)**")
            if not can_execute and not can_verify:
                st.caption("Sign in as Technician, Engineer, or Administrator to update task progress.")
            else:
                with st.form(f"update_wo_{sel['id']}"):
                    status_opts = [
                        s
                        for s in WORK_ORDER_STATUSES
                        if s != "Verified" or can_verify
                    ]
                    if not can_execute and can_verify:
                        status_opts = [sel["status"], "Verified"] if sel["status"] == "Completed" else [sel["status"]]
                    cur_idx = status_opts.index(sel["status"]) if sel["status"] in status_opts else 0
                    next_status = st.selectbox("Target Status", status_opts, index=cur_idx)
                    findings = st.text_area("Inspection Findings", value=sel["inspection_findings"], height=65)
                    actions = st.text_area("Maintenance Actions Taken", value=sel["maintenance_actions"], height=65)
                    comp_notes = st.text_area("Completion / Verification Notes", value=sel["completion_notes"], height=65)
                    downtime = st.number_input("Recorded Downtime (minutes)", min_value=0.0, value=0.0, step=5.0)
                    if st.form_submit_button("Save Work Order Progress"):
                        try:
                            work_order_service.update_work_order_progress(
                                sel["id"],
                                status=next_status,
                                inspection_findings=findings,
                                maintenance_actions=actions,
                                completion_notes=comp_notes,
                                downtime_minutes=downtime,
                                actor_user=actor,
                            )
                            st.success(f"Updated WO #{sel['id']} -> `{next_status}`.")
                            st.rerun()
                        except (WorkOrderServiceError, AuthorizationError) as exc:
                            render_error_state(str(exc), title="Update Failed")


if __name__ == "__main__":
    render_work_orders_page()
