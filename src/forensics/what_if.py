"""Module L: Non-destructive hypothetical What-If scenario simulator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS
from src.forensics.root_cause import score_root_cause_hypotheses
from src.ml.anomaly_detector import evaluate_engineering_thresholds
from src.ml.fault_classifier import predict_with_confidence
from src.ml.preprocessing import (
    PreprocessingError,
    build_past_only_features,
)

HYPOTHETICAL_LABEL = "Hypothetical scenario — not a prediction of plant behaviour."


def _summarize_sensors(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute descriptive statistics per populated numeric sensor column."""
    summary: dict[str, dict[str, float]] = {}
    for col in SENSOR_COLUMNS:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        summary[col] = {
            "mean": round(float(series.mean()), 3),
            "min": round(float(series.min()), 3),
            "max": round(float(series.max()), 3),
            "latest": round(float(series.iloc[-1]), 3),
        }
    return summary


def _score_iforest_bundle(
    df: pd.DataFrame,
    artifact: dict[str, Any],
    *,
    window: int,
) -> dict[str, Any] | None:
    """Apply a saved IsolationForest bundle on in-memory readings without mutating DB."""
    model = artifact.get("model")
    preprocessor = artifact.get("preprocessor")
    feature_names = artifact.get("feature_names")
    if model is None or preprocessor is None or not feature_names:
        return None
    try:
        present_sensors = tuple(
            c for c in SENSOR_COLUMNS if c in df.columns and df[c].notna().any()
        )
        feats_df, _ = build_past_only_features(
            df, sensor_cols=present_sensors, window=window
        )
        if not all(name in feats_df.columns for name in feature_names):
            return None
        x_mat = preprocessor.transform(feats_df[feature_names])
        scores = model.decision_function(x_mat)
        flagged = int(np.sum(scores < 0.0))
        return {
            "mean_score": round(float(np.mean(scores)), 4),
            "min_score": round(float(np.min(scores)), 4),
            "flagged_rows": flagged,
            "total_rows": len(scores),
        }
    except (PreprocessingError, ValueError, KeyError, TypeError):
        return None


def _score_classifier_bundle(
    df: pd.DataFrame,
    artifact: dict[str, Any],
    *,
    window: int,
) -> dict[str, Any] | None:
    """Apply a saved RandomForest bundle on in-memory readings with uncertainty gating."""
    model = artifact.get("model")
    preprocessor = artifact.get("preprocessor")
    if model is None or preprocessor is None:
        return None
    try:
        pred_df = predict_with_confidence(model, preprocessor, df, window=window)
        if pred_df.empty:
            return None
        latest = pred_df.iloc[-1]
        counts = pred_df["gated_prediction"].value_counts().to_dict()
        majority_label = str(next(iter(counts.keys())))
        return {
            "latest_gated_prediction": str(latest["gated_prediction"]),
            "latest_raw_prediction": str(latest["predicted_fault"]),
            "latest_confidence": round(float(latest["confidence"]), 4),
            "mean_confidence": round(float(pred_df["confidence"].mean()), 4),
            "majority_gated_prediction": majority_label,
            "gated_distribution": {str(k): int(v) for k, v in counts.items()},
        }
    except (PreprocessingError, ValueError, KeyError, TypeError):
        return None


def _evaluate_branch(
    df: pd.DataFrame,
    *,
    sensor_config: dict[str, Any] | None,
    anomaly_artifact: dict[str, Any] | None,
    classifier_artifact: dict[str, Any] | None,
    window: int,
) -> dict[str, Any]:
    """Compute threshold exceedances, rule hypotheses, and optional ML outputs."""
    thresholds = evaluate_engineering_thresholds(df, sensor_config=sensor_config)
    exceed_count = int((thresholds != "").sum()) if not thresholds.empty else 0
    hyp_res = score_root_cause_hypotheses(df, sensor_config=sensor_config)
    hypotheses = hyp_res["hypotheses"]
    top_hyp = hypotheses[0] if hypotheses else None

    ml_anomaly = (
        _score_iforest_bundle(df, anomaly_artifact, window=window)
        if anomaly_artifact is not None
        else None
    )
    ml_classifier = (
        _score_classifier_bundle(df, classifier_artifact, window=window)
        if classifier_artifact is not None
        else None
    )
    return {
        "row_count": len(df),
        "sensor_summary": _summarize_sensors(df),
        "threshold_exceedance_rows": exceed_count,
        "hypotheses": hypotheses,
        "top_hypothesis": top_hyp,
        "ml_anomaly": ml_anomaly,
        "ml_classifier": ml_classifier,
    }


def run_what_if_simulation(
    readings_df: pd.DataFrame,
    *,
    adjustments: dict[str, dict[str, float]] | None = None,
    sensor_config: dict[str, Any] | None = None,
    anomaly_artifact: dict[str, Any] | None = None,
    classifier_artifact: dict[str, Any] | None = None,
    window: int = 6,
) -> dict[str, Any]:
    """Run non-destructive baseline vs. modified scenario evaluation in memory."""
    if readings_df.empty:
        raise ValueError("Cannot simulate a what-if scenario on empty telemetry.")

    baseline_df = readings_df.copy()
    if "timestamp" in baseline_df.columns:
        baseline_df["timestamp"] = pd.to_datetime(baseline_df["timestamp"], utc=True)
        baseline_df = baseline_df.sort_values("timestamp").reset_index(drop=True)

    scenario_df = baseline_df.copy(deep=True)
    raw_adj = adjustments or {}
    assumptions: list[str] = []

    for sensor in SENSOR_COLUMNS:
        spec = raw_adj.get(sensor)
        if not spec or sensor not in scenario_df.columns:
            continue
        delta = float(spec.get("delta", 0.0))
        scale = float(spec.get("scale", 1.0))
        if np.isclose(delta, 0.0) and np.isclose(scale, 1.0):
            continue
        series = pd.to_numeric(scenario_df[sensor], errors="coerce")
        scenario_df[sensor] = (series * scale) + delta
        unit = ILLUSTRATIVE_SENSOR_RANGES[sensor].unit
        parts: list[str] = []
        if not np.isclose(scale, 1.0):
            parts.append(f"scale ×{scale:.2f}")
        if not np.isclose(delta, 0.0):
            parts.append(f"offset {delta:+.2f} {unit}")
        assumptions.append(f"Hypothetical override on {sensor}: {', '.join(parts)}.")

    if not assumptions:
        assumptions.append("No sensor overrides applied (scenario equals baseline).")
    assumptions.append(
        "Historical SQLite sensor_readings remain unmodified; overrides apply linearly in memory."
    )

    baseline_out = _evaluate_branch(
        baseline_df,
        sensor_config=sensor_config,
        anomaly_artifact=anomaly_artifact,
        classifier_artifact=classifier_artifact,
        window=window,
    )
    scenario_out = _evaluate_branch(
        scenario_df,
        sensor_config=sensor_config,
        anomaly_artifact=anomaly_artifact,
        classifier_artifact=classifier_artifact,
        window=window,
    )

    base_map = {h["hypothesis_id"]: h for h in baseline_out["hypotheses"]}
    comparison: list[dict[str, Any]] = []
    for sh in scenario_out["hypotheses"]:
        bh = base_map.get(sh["hypothesis_id"])
        b_score = bh["score"] if bh else 0.0
        comparison.append(
            {
                "hypothesis_id": sh["hypothesis_id"],
                "title": sh["title"],
                "baseline_score": b_score,
                "scenario_score": sh["score"],
                "delta_score": round(sh["score"] - b_score, 1),
                "baseline_band": bh["confidence_band"] if bh else "Unknown",
                "scenario_band": sh["confidence_band"],
            }
        )

    ml_notes: list[str] = []
    if anomaly_artifact is None:
        ml_notes.append(
            "No saved Isolation Forest artifact was provided; anomaly sensitivity skipped."
        )
    elif scenario_out["ml_anomaly"] is None:
        ml_notes.append(
            "Saved Isolation Forest schema did not match window columns; anomaly sensitivity skipped."
        )
    if classifier_artifact is None:
        ml_notes.append(
            "No saved Random Forest classifier artifact was provided; fault-class sensitivity skipped."
        )
    elif scenario_out["ml_classifier"] is None:
        ml_notes.append(
            "Saved Random Forest classifier could not score this window cleanly."
        )

    return {
        "hypothetical_label": HYPOTHETICAL_LABEL,
        "assumptions": assumptions,
        "baseline": baseline_out,
        "scenario": scenario_out,
        "hypothesis_comparison": comparison,
        "scenario_df": scenario_df,
        "ml_notes": ml_notes,
    }


__all__ = ["HYPOTHETICAL_LABEL", "run_what_if_simulation"]
