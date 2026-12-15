"""Phase 1: Benchmark Validation & Leakage-Free ML Model Evaluation Page."""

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
from src.services.evaluation_service import (
    SOURCE_PUBLIC_BENCHMARK_AI4I,
    SOURCE_SYNTHETIC_DEMO,
    EvaluationServiceError,
    list_available_evaluation_sources,
    list_evaluation_history,
    run_benchmark_evaluation_suite,
)


def _render_confusion_heatmap(
    cm: list[list[int]],
    labels: list[str],
    *,
    title: str,
) -> go.Figure:
    """Render an annotated Plotly confusion matrix heatmap with readable text."""
    text_matrix = [[str(cell) for cell in row] for row in cm]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=text_matrix,
            texttemplate="%{text}",
            colorscale=[[0.0, "#F8FAFC"], [0.5, "#93C5FD"], [1.0, "#0F4C81"]],
            showscale=True,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    apply_industrial_chart_style(
        fig,
        title=title,
        height=360,
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        hovermode="closest",
        show_legend=False,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def _source_badge_key(source_key: str) -> str:
    """Map source key to UI badge style key."""
    if source_key == SOURCE_PUBLIC_BENCHMARK_AI4I:
        return "public benchmark"
    if source_key == SOURCE_SYNTHETIC_DEMO:
        return "synthetic"
    return "uploaded csv"


def _fmt_pct(val: float | None) -> str:
    """Format 0-1 ratio cleanly as percentage string."""
    if val is None:
        return "N/A"
    return f"{val * 100.0:.2f}%"


def _fmt_num(val: float | None) -> str:
    """Format scalar metric with 4 decimals."""
    if val is None:
        return "N/A"
    return f"{val:.4f}"


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_public_benchmark_preview(
    target_mode: str = "binary",
    train_ratio: float = 0.75,
    contamination: float = 0.035,
) -> dict[str, Any]:
    """Cache read-only evaluation on immutable SHA-256 verified AI4I 2020 benchmark."""
    return run_benchmark_evaluation_suite(
        source_key=SOURCE_PUBLIC_BENCHMARK_AI4I,
        target_mode=target_mode,
        train_ratio=train_ratio,
        contamination=contamination,
        persist_runs=False,
    )


def render_model_evaluation_page() -> None:
    """Render leakage-free preprocessing diagnostics, AI4I/DB benchmark evaluation, and history."""
    render_app_header(
        "Model Evaluation & Benchmark Validation",
        "Leakage-free evaluation across verified public benchmark (AI4I 2020), synthetic demo, and uploaded CSVs",
    )

    try:
        sources = list_available_evaluation_sources()
    except EvaluationServiceError as exc:
        render_error_state(str(exc), title="Evaluation Inventory Failed")
        return

    render_section_heading(
        "1. Dataset Provenance Inventory (Strictly Separated)",
        "Benchmark datasets, synthetic demo telemetry, and uploaded plant CSVs are never mixed during evaluation.",
    )

    cols = st.columns(len(sources))
    for col, src in zip(cols, sources, strict=True):
        with col:
            badge_html = format_status_badge_html(_source_badge_key(src["source_key"]))
            st.markdown(badge_html, unsafe_allow_html=True)
            render_kpi_card(
                src["display_name"].split("—")[0].strip(),
                f"{src['labelled_rows']:,} labelled",
                delta=src["status_note"],
                tone="healthy" if src["available"] else "warning",
            )

    source_map = {s["source_key"]: s for s in sources}
    available_keys = [s["source_key"] for s in sources if s["available"]]
    all_keys = [s["source_key"] for s in sources]

    default_key = (
        SOURCE_PUBLIC_BENCHMARK_AI4I
        if SOURCE_PUBLIC_BENCHMARK_AI4I in available_keys
        else (available_keys[0] if available_keys else all_keys[0])
    )

    render_section_heading(
        "2. Evaluation Run Configuration",
        "Chronological split enforces train_max < test_min; imputation, outlier bounds, and scaling fit strictly on train.",
    )
    c1, c2, c3, c4 = st.columns([2.2, 1.1, 1.1, 1.1])
    with c1:
        selected_source = st.selectbox(
            "Dataset Source",
            options=all_keys,
            index=all_keys.index(default_key),
            format_func=lambda k: source_map[k]["display_name"],
        )
    with c2:
        target_mode = st.selectbox(
            "Classification Target",
            options=["binary", "multiclass"],
            format_func=lambda m: (
                "Binary (normal vs failure)" if m == "binary" else "Multiclass (fault modes)"
            ),
        )
    with c3:
        train_ratio = st.slider(
            "Train Split Ratio",
            min_value=0.60,
            max_value=0.85,
            value=0.75,
            step=0.05,
        )
    with c4:
        contamination = st.slider(
            "IF Contamination",
            min_value=0.01,
            max_value=0.15,
            value=0.035,
            step=0.005,
            help="Expected baseline anomaly rate passed only to unsupervised Isolation Forest.",
        )

    b_col1, b_col2 = st.columns([1.2, 2.8])
    with b_col1:
        persist_run = st.checkbox("Persist run to ModelRun history", value=True)
    with b_col2:
        run_clicked = st.button(
            "Run Benchmark & ML Evaluation Suite",
            type="primary",
            disabled=not source_map[selected_source]["available"],
        )

    if not source_map[selected_source]["available"]:
        render_empty_state(
            source_map[selected_source]["status_note"],
            title="Selected Source Unavailable",
            suggestion="Select the verified AI4I 2020 public benchmark or upload/seed labelled data first.",
        )

    cache_key = "phase1_latest_eval_result"
    if run_clicked and source_map[selected_source]["available"]:
        try:
            with st.spinner("Running leakage-free preprocessing & model evaluation..."):
                st.session_state[cache_key] = run_benchmark_evaluation_suite(
                    source_key=selected_source,
                    target_mode=target_mode,
                    train_ratio=train_ratio,
                    contamination=contamination,
                    persist_runs=persist_run,
                )
        except EvaluationServiceError as exc:
            render_error_state(str(exc), title="Evaluation Failed")
    elif cache_key not in st.session_state and source_map[default_key]["available"]:
        try:
            # Initial read-only evaluation on first page visit (does not mutate DB until button click)
            if default_key == SOURCE_PUBLIC_BENCHMARK_AI4I:
                st.session_state[cache_key] = _cached_public_benchmark_preview(
                    target_mode="binary",
                    train_ratio=0.75,
                    contamination=0.035,
                )
            else:
                st.session_state[cache_key] = run_benchmark_evaluation_suite(
                    source_key=default_key,
                    target_mode="binary",
                    train_ratio=0.75,
                    contamination=0.035,
                    persist_runs=False,
                )
        except EvaluationServiceError as exc:
            render_error_state(str(exc), title="Initial Benchmark Evaluation Failed")

    result: dict[str, Any] | None = st.session_state.get(cache_key)
    if result:
        prov = result["provenance"]
        pre = result["preprocessing"]
        rf_block = result["supervised_random_forest"]
        rf_ev = rf_block["evaluation"]
        iso_block = result["unsupervised_isolation_forest"]
        iso_ev = iso_block["evaluation"]

        st.markdown(
            format_status_badge_html(_source_badge_key(result["source_key"]))
            + f" **{prov.get('dataset_name', result['source_key'])}** — Target mode: `{result['target_mode']}`",
            unsafe_allow_html=True,
        )
        if result["source_key"] == SOURCE_PUBLIC_BENCHMARK_AI4I:
            st.info(
                f"**Provenance Verified (SHA-256):** `{prov.get('sha256')}` | "
                f"**License:** {prov.get('license')} | **DOI:** {prov.get('doi')} | "
                f"{prov.get('limitation_note')}"
            )
        elif result["source_key"] == SOURCE_SYNTHETIC_DEMO:
            st.warning(
                "**SYNTHETIC DEMO EVALUATION:** Metrics above reflect synthetic demo telemetry "
                "(`source_label='synthetic_demo'`) and must not be cited as real industrial performance."
            )

        render_section_heading(
            "3. Leakage-Free Preprocessing & Split Audit",
            "Missingness, deduplication, Tukey IQR outlier checks, feature selection, and StandardScaler fitted on train split only.",
        )
        p1, p2, p3, p4, p5, p6 = st.columns(6)
        with p1:
            render_kpi_card("Raw Rows", f"{pre['total_rows_raw']:,}", tone="neutral")
        with p2:
            render_kpi_card("Duplicates Removed", pre["duplicates_removed"], tone="neutral")
        with p3:
            render_kpi_card("Missing Cells", pre["total_missing_cells"], tone="neutral")
        with p4:
            render_kpi_card(
                "Selected Features",
                f"{pre['selected_feature_count']}/{pre['engineered_feature_count']}",
                tone="healthy",
            )
        with p5:
            render_kpi_card(
                "Train Split",
                f"{pre['split_proof']['train_count']:,}",
                delta=f"Max: {pre['split_proof']['train_end'][:19]}",
                tone="neutral",
            )
        with p6:
            render_kpi_card(
                "Test Split",
                f"{pre['split_proof']['test_count']:,}",
                delta=f"Min: {pre['split_proof']['test_start'][:19]}",
                tone="healthy" if pre["split_proof"]["leakage_free_verified"] else "critical",
            )

        with st.expander("Train-Only Outlier Analysis (Tukey IQR) & Class Support", expanded=False):
            out_df = pd.DataFrame(pre["outlier_analysis_train_only"]["per_feature"])
            if not out_df.empty:
                st.dataframe(out_df, use_container_width=True, hide_index=True)
            if pre["dropped_features"]:
                st.caption("Dropped near-constant/uninformative features:")
                st.dataframe(pd.DataFrame(pre["dropped_features"]), use_container_width=True, hide_index=True)
            sc1, sc2 = st.columns(2)
            with sc1:
                st.caption("Training Class Counts")
                st.json(pre["train_class_counts"])
            with sc2:
                st.caption("Held-Out Test Class Counts")
                st.json(pre["test_class_counts"])

        render_section_heading(
            "4. Model Performance Comparison: Supervised Classifier vs. Unsupervised Anomaly Detector",
            "Random Forest trains with historical failure labels; Isolation Forest fits earlier baseline telemetry WITHOUT labels.",
        )

        sup_col, unsup_col = st.columns(2)
        rf_bin = rf_ev.get("binary_fault_detection") or {}
        with sup_col:
            st.markdown("#### Supervised Fault Classifier (`RandomForestClassifier`)")
            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card("Accuracy", _fmt_pct(rf_ev["accuracy"]), tone="healthy")
                render_kpi_card(
                    "Binary FPR (False Alarm)",
                    _fmt_pct(rf_bin.get("fpr", rf_ev["macro_fpr"])),
                    tone="warning",
                )
            with k2:
                render_kpi_card("Macro Precision", _fmt_pct(rf_ev["macro_precision"]), tone="neutral")
                render_kpi_card("Macro Recall", _fmt_pct(rf_ev["macro_recall"]), tone="neutral")
            with k3:
                render_kpi_card("Macro F1-Score", _fmt_pct(rf_ev["macro_f1"]), tone="healthy")
                render_kpi_card(
                    "Binary FNR (Missed Fault)",
                    _fmt_pct(rf_bin.get("fnr", rf_ev["macro_fnr"])),
                    tone="critical" if (rf_bin.get("fnr", 0.0) or 0.0) > 0.2 else "neutral",
                )
            st.caption(
                f"Always-Normal Baseline Accuracy: {_fmt_pct(rf_ev['always_normal_baseline']['accuracy'])} | "
                f"Uncertain Gated Predictions (< {rf_ev['confidence_threshold']:.2f}): "
                f"{rf_ev['uncertain_count']} ({rf_ev['uncertain_pct']:.1f}%)"
            )

        with unsup_col:
            st.markdown("#### Unsupervised Anomaly Detector (`IsolationForest`)")
            if not iso_ev.get("available"):
                render_empty_state(
                    iso_ev.get("reason", "Post-hoc labels unavailable."),
                    title="Unsupervised Label Audit Unavailable",
                )
            else:
                u1, u2, u3 = st.columns(3)
                with u1:
                    render_kpi_card("Accuracy", _fmt_pct(iso_ev["accuracy"]), tone="neutral")
                    render_kpi_card("FPR (False Alarm)", _fmt_pct(iso_ev["fpr"]), tone="warning")
                with u2:
                    render_kpi_card("Precision", _fmt_pct(iso_ev["precision"]), tone="neutral")
                    render_kpi_card("Recall", _fmt_pct(iso_ev["recall"]), tone="neutral")
                with u3:
                    render_kpi_card("F1-Score", _fmt_pct(iso_ev["f1"]), tone="neutral")
                    render_kpi_card("FNR (Missed Fault)", _fmt_pct(iso_ev["fnr"]), tone="warning")
                st.caption(
                    f"Contamination: {iso_block['contamination']:.3f} | "
                    f"ROC-AUC: {_fmt_num(iso_ev.get('roc_auc'))} | "
                    f"Score Separation (Normal - Fault): {_fmt_num(iso_ev.get('score_separation'))}"
                )

        cm_col1, cm_col2 = st.columns(2)
        with cm_col1:
            st.plotly_chart(
                _render_confusion_heatmap(
                    rf_ev["confusion_matrix"],
                    rf_ev["labels"],
                    title="Supervised Random Forest — Confusion Matrix",
                ),
                use_container_width=True,
            )
        with cm_col2:
            if iso_ev.get("available") and iso_ev.get("confusion_matrix"):
                st.plotly_chart(
                    _render_confusion_heatmap(
                        iso_ev["confusion_matrix"],
                        ["Normal (0)", "Fault / Anomaly (1)"],
                        title="Unsupervised Isolation Forest — Binary Confusion Matrix",
                    ),
                    use_container_width=True,
                )

        tab_cls, tab_imp = st.tabs(["Per-Class Metrics (Precision, Recall, F1, FPR, FNR)", "Top Feature Importances"])
        with tab_cls:
            st.dataframe(pd.DataFrame(rf_ev["per_class_metrics"]), use_container_width=True, hide_index=True)
        with tab_imp:
            imp_df = pd.DataFrame(rf_block["feature_importances"])
            if not imp_df.empty:
                fig_imp = go.Figure(
                    go.Bar(
                        x=imp_df["importance"][::-1],
                        y=imp_df["feature"][::-1],
                        orientation="h",
                        marker_color=INDUSTRIAL_CHART_COLORS[0],
                    )
                )
                apply_industrial_chart_style(
                    fig_imp,
                    title="Top Random Forest Feature Importances (Train Split Only)",
                    height=340,
                    xaxis_title="Gini Importance",
                    yaxis_title="Feature",
                    hovermode="y unified",
                    show_legend=False,
                )
                st.plotly_chart(fig_imp, use_container_width=True)

    render_section_heading(
        "5. Persisted Model Evaluation History",
        "Stored SQLite ModelRun evaluations with explicit source provenance tags.",
    )
    filter_mode = st.radio(
        "History Filter",
        options=["Current Source Only", "All Sources"],
        horizontal=True,
    )
    try:
        history = list_evaluation_history(
            source_key=selected_source if filter_mode == "Current Source Only" else None
        )
        if history:
            st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
        else:
            render_empty_state(
                "No persisted ModelRun evaluations recorded for this filter yet.",
                title="No Evaluation History",
                suggestion="Click 'Run Benchmark & ML Evaluation Suite' with 'Persist run to ModelRun history' checked.",
            )
    except EvaluationServiceError as exc:
        render_error_state(str(exc), title="History Load Failed")


if __name__ == "__main__":
    render_model_evaluation_page()
