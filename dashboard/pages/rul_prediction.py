"""Phase 4: Remaining Useful Life (RUL) Prediction Dashboard Page (NASA C-MAPSS FD001)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui import (
    INDUSTRIAL_CHART_COLORS,
    apply_industrial_chart_style,
    format_status_badge_html,
    render_app_header,
    render_empty_state,
    render_error_state,
    render_kpi_card,
    render_section_heading,
)
from src.ml.rul_predictor import RUL_DISCLAIMER
from src.services import rul_service
from src.services.rul_service import RulServiceError


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_default_rul_experiment() -> dict[str, Any]:
    """Cache read-only default FD001 experiment to keep page loads fast."""
    return rul_service.run_cmapss_rul_pipeline(
        model_selection="auto",
        rul_cap=125,
        persist_run=False,
    )


def _plot_actual_vs_predicted(unit_summary_df: pd.DataFrame) -> go.Figure:
    """Scatter plot of predicted vs ground-truth RUL across held-out FD001 test units."""
    fig = go.Figure()
    max_val = float(
        max(
            unit_summary_df["actual_rul"].max(),
            unit_summary_df["predicted_rul"].max(),
            10.0,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            name="Ideal (Predicted = Actual)",
            line={"color": "#64748B", "dash": "dash", "width": 1.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=unit_summary_df["actual_rul"],
            y=unit_summary_df["predicted_rul"],
            mode="markers",
            name="Test Engines",
            text=[f"Unit #{u}" for u in unit_summary_df["unit_id"]],
            marker={"color": INDUSTRIAL_CHART_COLORS[0], "size": 8, "opacity": 0.85},
            hovertemplate="%{text}<br>Actual RUL: %{x:.1f} cyc<br>Predicted RUL: %{y:.1f} cyc<extra></extra>",
        )
    )
    apply_industrial_chart_style(
        fig,
        title="Actual vs. Predicted Last-Cycle RUL (100 Held-Out Test Units)",
        height=350,
        xaxis_title="Actual Remaining Useful Life (cycles)",
        yaxis_title="Predicted Remaining Useful Life (cycles)",
        hovermode="closest",
    )
    return fig


def _plot_error_histogram(errors: list[float]) -> go.Figure:
    """Histogram of prediction errors (y_pred - y_true) showing early vs late bias."""
    fig = go.Figure(
        data=go.Histogram(
            x=errors,
            nbinsx=24,
            marker_color=INDUSTRIAL_CHART_COLORS[1],
            name="Prediction Error",
        )
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color="#0F172A", annotation_text="0 Error")
    apply_industrial_chart_style(
        fig,
        title="RUL Error Distribution (Negative = Early/Safe, Positive = Late/Optimistic)",
        height=350,
        xaxis_title="Error (Predicted - Actual cycles)",
        yaxis_title="Engine Count",
        hovermode="x",
        show_legend=False,
    )
    return fig


def _plot_engine_trajectory(unit_df: pd.DataFrame, unit_id: int) -> go.Figure:
    """Plot predicted RUL vs true RUL curve across observed cycles for one test engine."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=unit_df["cycle"],
            y=unit_df["true_rul_capped"],
            mode="lines",
            name="True RUL (Capped)",
            line={"color": "#475569", "dash": "dash", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=unit_df["cycle"],
            y=unit_df["predicted_rul"],
            mode="lines",
            name="Predicted RUL",
            line={"color": INDUSTRIAL_CHART_COLORS[0], "width": 2.5},
        )
    )
    apply_industrial_chart_style(
        fig,
        title=f"Engine Unit #{unit_id} — Cycle Degradation & Predicted RUL Trajectory",
        height=350,
        xaxis_title="Operational Cycle",
        yaxis_title="Remaining Useful Life (cycles)",
        hovermode="x unified",
    )
    return fig


def render_rul_prediction_page() -> None:
    """Render C-MAPSS FD001 RUL evaluation, model selection, and unit degradation views."""
    render_app_header(
        "Remaining Useful Life (RUL) Prediction",
        "Engine-separated degradation regression evaluated on verified NASA C-MAPSS FD001 benchmark",
    )
    st.info(RUL_DISCLAIMER)

    render_section_heading(
        "1. Benchmark Model Training & Evaluation Controls",
        "Models train strictly on engine-separated FD001 trajectories; never generates RUL from a single reading.",
    )
    c1, c2, c3, c4 = st.columns([1.4, 1.0, 1.0, 1.3])
    with c1:
        model_choice = st.selectbox(
            "Regression Model Selection",
            options=["auto", "hist_gbr", "random_forest"],
            format_func=lambda m: {
                "auto": "Auto-Select Best by Engine-Val RMSE (HistGBR vs RF)",
                "hist_gbr": "HistGradientBoostingRegressor",
                "random_forest": "RandomForestRegressor",
            }[m],
        )
    with c2:
        rul_cap = st.slider("Piecewise RUL Cap (cycles)", 90, 150, 125, step=5)
    with c3:
        persist_run = st.checkbox("Persist run to ModelRun history", value=True)
    with c4:
        st.write("")
        run_btn = st.button("Train & Evaluate RUL Pipeline", type="primary")

    cache_key = "phase4_rul_result"
    if run_btn:
        try:
            with st.spinner("Training engine-separated C-MAPSS RUL regression pipeline..."):
                st.session_state[cache_key] = rul_service.run_cmapss_rul_pipeline(
                    model_selection=model_choice,
                    rul_cap=rul_cap,
                    persist_run=persist_run,
                )
        except RulServiceError as exc:
            render_error_state(str(exc), title="RUL Pipeline Error")
    elif cache_key not in st.session_state:
        try:
            st.session_state[cache_key] = _cached_default_rul_experiment()
        except RulServiceError as exc:
            render_error_state(str(exc), title="Failed to Load NASA C-MAPSS FD001")
            return

    res: dict[str, Any] | None = st.session_state.get(cache_key)
    if not res:
        return

    prov = res["provenance"]
    test_m = res["final_test_metrics"]
    val_m = res["selected_val_metrics"]
    unit_summary_df: pd.DataFrame = res["unit_summary_df"]
    test_scored_df: pd.DataFrame = res["test_scored_df"]

    st.markdown(
        format_status_badge_html("nasa benchmark")
        + f" **{prov['dataset_name']}** | Reference: {prov['reference']} | "
        + f"Selected Regressor: `{res['selected_model_type']}`",
        unsafe_allow_html=True,
    )

    render_section_heading(
        "2. Held-Out Test & Engine-Validation Metrics",
        "Evaluated at last observed cycle of each held-out test unit against ground-truth RUL_FD001.txt.",
    )
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Test MAE", f"{test_m['mae']:.2f} cyc", delta=f"Val MAE: {val_m['mae']:.2f}", tone="healthy")
    with k2:
        render_kpi_card("Test RMSE", f"{test_m['rmse']:.2f} cyc", delta=f"Val RMSE: {val_m['rmse']:.2f}", tone="neutral")
    with k3:
        render_kpi_card("Mean Bias Error", f"{test_m['mean_prediction_error']:+.2f} cyc", tone="neutral")
    with k4:
        render_kpi_card(
            "NASA Asymmetric Score",
            f"{test_m['nasa_asymmetric_score']:.1f}",
            delta=f"Mean/unit: {test_m['nasa_mean_score']:.2f}",
            tone="warning",
        )
    with k5:
        render_kpi_card("Early / Safe Pred %", f"{test_m['early_prediction_pct']:.1f}%", tone="healthy")
    with k6:
        render_kpi_card(
            "Active FD001 Sensors",
            f"{len(res['active_sensors'])}/21",
            delta=f"Dropped {len(res['dropped_sensors'])} constant",
            tone="neutral",
        )

    with st.expander("Empirical Candidate Model Comparison & Provenance Checksums", expanded=False):
        st.dataframe(pd.DataFrame(res["candidate_comparison"]), use_container_width=True, hide_index=True)
        file_rows = [
            {"file": name, "bytes": info["size_bytes"], "sha256_lf": info["sha256"], "verified": info["checksum_verified"]}
            for name, info in prov["files"].items()
        ]
        st.dataframe(pd.DataFrame(file_rows), use_container_width=True, hide_index=True)
        st.caption(prov["limitation_note"])

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(_plot_actual_vs_predicted(unit_summary_df), use_container_width=True)
    with c_right:
        st.plotly_chart(_plot_error_histogram(test_m["errors"]), use_container_width=True)

    render_section_heading(
        "3. Engine Unit Degradation & RUL Trajectory Explorer",
        "Inspect predicted RUL trajectory across operational cycles alongside degrading HPC sensor measurements.",
    )
    unit_ids = unit_summary_df["unit_id"].tolist()
    u_col1, u_col2 = st.columns([1.2, 2.8])
    with u_col1:
        selected_unit = st.selectbox(
            "Select Test Engine Unit",
            options=unit_ids,
            format_func=lambda u: f"Engine Unit #{u}",
        )
        u_row = unit_summary_df[unit_summary_df["unit_id"] == selected_unit].iloc[0]
        render_kpi_card(
            f"Unit #{selected_unit} Predicted RUL",
            f"{u_row['predicted_rul']:.1f} cycles",
            delta=f"Actual RUL: {u_row['actual_rul']:.0f} cycles (err: {u_row['error']:+.1f})",
            tone="critical" if u_row["predicted_rul"] < 25 else "healthy",
        )
    with u_col2:
        unit_traj = rul_service.get_unit_degradation_series(test_scored_df, int(selected_unit))
        st.plotly_chart(
            _plot_engine_trajectory(unit_traj, int(selected_unit)),
            use_container_width=True,
        )

    render_section_heading(
        "4. Persisted RUL Evaluation History",
        "Stored C-MAPSS ModelRun experiment records in SQLite/PostgreSQL.",
    )
    try:
        hist = rul_service.list_rul_history()
        if hist:
            st.dataframe(pd.DataFrame(hist), use_container_width=True, hide_index=True)
        else:
            render_empty_state(
                "No persisted RUL runs recorded yet.",
                title="No Saved RUL History",
                suggestion="Click 'Train & Evaluate RUL Pipeline' with 'Persist run to ModelRun history' checked.",
            )
    except RulServiceError as exc:
        render_error_state(str(exc), title="History Load Failed")


if __name__ == "__main__":
    render_rul_prediction_page()
