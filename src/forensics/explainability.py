"""Module M: ML model explainability, baseline deltas, and rule-evidence traceability."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS
from src.ml.preprocessing import (
    PreprocessingError,
    build_past_only_features,
    ensure_chronological_order,
)

MODEL_LIMITATIONS_NOTE = (
    "Model & Explainability Limitations: Random Forest MDI importance splits credit across "
    "correlated features, and permutation importance only measures predictive reliance on "
    "available (often synthetic) labelled history — neither proves physical causality. "
    "Rule thresholds are illustrative engineering bounds requiring human verification."
)


def _infer_base_sensor(feature_name: str) -> str:
    """Map an engineered feature name (e.g. 'temperature_roll_mean_6') to its base sensor."""
    for sensor in SENSOR_COLUMNS:
        if feature_name == sensor or feature_name.startswith(f"{sensor}_"):
            return sensor
    return "other"


def _build_features_per_machine(
    df: pd.DataFrame, *, sensor_cols: tuple[str, ...], window: int
) -> pd.DataFrame:
    """Compute past-only rolling/lag features separately per machine."""
    if "machine_id" not in df.columns:
        feats, _ = build_past_only_features(
            df, sensor_cols=sensor_cols, window=window
        )
        return feats
    parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("machine_id", sort=False):
        grp_sorted = ensure_chronological_order(grp)
        feats, _ = build_past_only_features(
            grp_sorted, sensor_cols=sensor_cols, window=window
        )
        feats.index = grp_sorted.index
        parts.append(feats)
    return pd.concat(parts).sort_index()


def compute_classifier_explainability(
    clf_bundle: dict[str, Any] | None,
    eval_df: pd.DataFrame | None = None,
    *,
    window: int = 6,
    random_seed: int = 42,
    top_n: int = 12,
) -> dict[str, Any]:
    """Compute global MDI importance, optional permutation importance, and sensor rollups."""
    if not clf_bundle or clf_bundle.get("model") is None:
        return {
            "available": False,
            "feature_importances": [],
            "sensor_summary": [],
            "permutation_evaluated": False,
            "note": "No trained Random Forest classifier artifact found. Train one on Anomaly Detection.",
            "limitations_note": MODEL_LIMITATIONS_NOTE,
        }

    model = clf_bundle["model"]
    preprocessor = clf_bundle.get("preprocessor")
    feature_names = list(clf_bundle.get("feature_names") or [])
    mdi_values = getattr(model, "feature_importances_", None)
    if mdi_values is None or len(mdi_values) != len(feature_names):
        return {
            "available": False,
            "feature_importances": [],
            "sensor_summary": [],
            "permutation_evaluated": False,
            "note": "Saved classifier artifact is missing aligned feature_importances_.",
            "limitations_note": MODEL_LIMITATIONS_NOTE,
        }

    perm_mean: np.ndarray | None = None
    perm_std: np.ndarray | None = None
    perm_note = "Permutation importance skipped (requires >=10 labelled evaluation rows with >=2 classes)."

    if (
        eval_df is not None
        and not eval_df.empty
        and preprocessor is not None
        and "failure_label" in eval_df.columns
    ):
        labelled = eval_df[
            eval_df["failure_label"].notna()
            & (eval_df["failure_label"].astype(str).str.strip() != "")
        ].copy()
        y_vals = labelled["failure_label"].astype(str).str.strip()
        if len(labelled) >= 10 and y_vals.nunique() >= 2:
            try:
                ordered = ensure_chronological_order(labelled)
                active_sensors = tuple(
                    c
                    for c in SENSOR_COLUMNS
                    if c in ordered.columns and ordered[c].notna().any()
                )
                feats_df = _build_features_per_machine(
                    ordered, sensor_cols=active_sensors, window=window
                )
                if all(name in feats_df.columns for name in feature_names):
                    x_mat = preprocessor.transform(feats_df[feature_names])
                    perm = permutation_importance(
                        model,
                        x_mat,
                        y_vals.loc[ordered.index].tolist(),
                        n_repeats=5,
                        random_state=random_seed,
                    )
                    perm_mean = perm.importances_mean
                    perm_std = perm.importances_std
                    perm_note = (
                        f"Permutation importance computed across {len(labelled)} labelled rows "
                        "(5 repeats)."
                    )
            except (PreprocessingError, ValueError, KeyError, TypeError) as exc:
                perm_note = f"Permutation importance unavailable on this slice: {exc}"

    rows: list[dict[str, Any]] = []
    sensor_totals: dict[str, dict[str, float]] = {}
    for idx, fname in enumerate(feature_names):
        mdi = float(mdi_values[idx])
        base = _infer_base_sensor(fname)
        p_m = round(float(perm_mean[idx]), 5) if perm_mean is not None else None
        p_s = round(float(perm_std[idx]), 5) if perm_std is not None else None
        rows.append(
            {
                "feature": fname,
                "base_sensor": base,
                "mdi_importance": round(mdi, 5),
                "permutation_importance": p_m,
                "permutation_std": p_s,
            }
        )
        bucket = sensor_totals.setdefault(
            base, {"mdi_importance": 0.0, "permutation_importance": 0.0}
        )
        bucket["mdi_importance"] += mdi
        if p_m is not None:
            bucket["permutation_importance"] += p_m

    sort_key = (
        (lambda r: (r["permutation_importance"] or 0.0, r["mdi_importance"]))
        if perm_mean is not None
        else (lambda r: r["mdi_importance"])
    )
    rows.sort(key=sort_key, reverse=True)

    sensor_summary = sorted(
        [
            {
                "sensor": s,
                "mdi_importance": round(vals["mdi_importance"], 4),
                "permutation_importance": (
                    round(vals["permutation_importance"], 4)
                    if perm_mean is not None
                    else None
                ),
            }
            for s, vals in sensor_totals.items()
        ],
        key=lambda r: r["mdi_importance"],
        reverse=True,
    )

    return {
        "available": True,
        "feature_importances": rows[: max(1, top_n)],
        "sensor_summary": sensor_summary,
        "permutation_evaluated": perm_mean is not None,
        "note": perm_note,
        "limitations_note": MODEL_LIMITATIONS_NOTE,
    }


def compute_case_baseline_deltas(
    case_df: pd.DataFrame,
    baseline_df: pd.DataFrame | None = None,
    *,
    sensor_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compare per-sensor case statistics against an earlier baseline reference."""
    if case_df.empty:
        return []
    ref_df = (
        baseline_df
        if baseline_df is not None and not baseline_df.empty
        else case_df.iloc[: max(3, len(case_df) // 4)]
    )
    cfg = sensor_config or {}
    deltas: list[dict[str, Any]] = []
    for sensor in SENSOR_COLUMNS:
        if sensor not in case_df.columns:
            continue
        c_series = pd.to_numeric(case_df[sensor], errors="coerce").dropna()
        r_series = pd.to_numeric(ref_df.get(sensor, pd.Series(dtype=float)), errors="coerce").dropna()
        if c_series.empty:
            continue
        spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
        entry = cfg.get(sensor, {}) if isinstance(cfg.get(sensor), dict) else {}
        unit = str(entry.get("unit", spec.unit))
        w_low = entry.get("warn_low", spec.warn_low)
        w_high = entry.get("warn_high", spec.warn_high)

        c_mean = float(c_series.mean())
        c_peak = float(c_series.max())
        b_med = float(r_series.median()) if not r_series.empty else c_mean
        b_std = max(0.25, float(r_series.std(ddof=0))) if not r_series.empty else 1.0
        delta_mean = c_mean - b_med
        z_score = delta_mean / b_std
        deltas.append(
            {
                "sensor": sensor,
                "unit": unit,
                "baseline_median": round(b_med, 3),
                "case_mean": round(c_mean, 3),
                "case_peak": round(c_peak, 3),
                "delta_mean": round(delta_mean, 3),
                "z_score_vs_baseline": round(z_score, 2),
                "warn_bounds": f"[{w_low}, {w_high}] {unit}",
            }
        )
    deltas.sort(key=lambda d: abs(d["z_score_vs_baseline"]), reverse=True)
    return deltas


def flatten_rule_evidence_traceability(
    scored_hypotheses: dict[str, Any],
) -> list[dict[str, Any]]:
    """Flatten hypothesis rule breakdowns into one traceable audit table."""
    records: list[dict[str, Any]] = []
    for hyp in scored_hypotheses.get("hypotheses", []):
        for rule in hyp.get("rule_breakdown", []):
            ev_ids = rule.get("evidence_ids") or []
            records.append(
                {
                    "hypothesis_id": hyp["hypothesis_id"],
                    "hypothesis_title": hyp["title"],
                    "hypothesis_score": hyp["score"],
                    "rule_id": rule["rule_id"],
                    "threshold": rule.get("threshold", "-"),
                    "observed_value": rule.get("observed_value", "-"),
                    "points": rule.get("points", 0.0),
                    "evidence_ids": ", ".join(f"#{eid}" for eid in ev_ids) or "telemetry-derived",
                    "description": rule.get("description", ""),
                }
            )
    return records


__all__ = [
    "MODEL_LIMITATIONS_NOTE",
    "compute_case_baseline_deltas",
    "compute_classifier_explainability",
    "flatten_rule_evidence_traceability",
]
