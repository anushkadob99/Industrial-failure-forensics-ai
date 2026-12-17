"""Leakage-free Remaining Useful Life (RUL) regression pipeline for C-MAPSS."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_RANDOM_SEED
from src.data.cmapss import CMAPSS_SENSOR_COLUMNS

MIN_CYCLES_FOR_RUL = 5

RUL_DISCLAIMER = (
    "RUL predictions apply strictly to multi-cycle engine degradation histories matching the "
    "NASA C-MAPSS FD001 domain (Sea Level, HPC fault mode). Single-point sensor readings are "
    "never used to fabricate remaining life estimates, and benchmark accuracy does not transfer "
    "automatically to different industrial machinery without site-specific validation."
)


class RulPredictorError(ValueError):
    """Raised when C-MAPSS preprocessing, engine splitting, or RUL regression fails."""


def select_informative_cmapss_sensors(
    train_df: pd.DataFrame,
    *,
    candidate_sensors: Sequence[str] = CMAPSS_SENSOR_COLUMNS,
    min_std: float = 1e-4,
) -> tuple[list[str], list[str]]:
    """Select non-constant C-MAPSS sensor channels fit strictly on training engine rows."""
    if train_df.empty:
        raise RulPredictorError("Cannot select sensors on empty training DataFrame.")
    kept: list[str] = []
    dropped: list[str] = []
    for col in candidate_sensors:
        if col not in train_df.columns:
            dropped.append(col)
            continue
        series = pd.to_numeric(train_df[col], errors="coerce").dropna()
        if series.empty or float(series.std(ddof=0)) <= min_std:
            dropped.append(col)
        else:
            kept.append(col)
    if not kept:
        raise RulPredictorError("Zero informative sensor channels remained after variance check.")
    return kept, dropped


def build_cmapss_cycle_features(
    df: pd.DataFrame,
    *,
    active_sensors: Sequence[str],
    window: int = 5,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal per-engine cycle features (no future cycle or cross-unit leakage)."""
    if df.empty:
        raise RulPredictorError("Input trajectory DataFrame is empty.")
    if window < 2:
        raise RulPredictorError("Rolling window must be at least 2 cycles.")

    ordered = df.sort_values(["unit_id", "cycle"], ascending=[True, True])
    feat_dict: dict[str, pd.Series] = {
        "cycle": pd.to_numeric(ordered["cycle"], errors="coerce").astype(float)
    }
    feature_names = ["cycle", *active_sensors]
    grouped_obj = ordered.groupby("unit_id", sort=False)

    for col in active_sensors:
        series = pd.to_numeric(ordered[col], errors="coerce").astype(float)
        feat_dict[col] = series
        g_col = grouped_obj[col]
        rm = g_col.rolling(window=window, min_periods=1).mean().reset_index(level=0, drop=True)
        rs = (
            g_col.rolling(window=window, min_periods=1)
            .std()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
        )
        diff = g_col.diff(periods=window).fillna(0.0)
        feat_dict[f"{col}_rm{window}"] = rm
        feat_dict[f"{col}_rs{window}"] = rs
        feat_dict[f"{col}_d{window}"] = diff
        feature_names.extend([f"{col}_rm{window}", f"{col}_rs{window}", f"{col}_d{window}"])

    features_df = pd.DataFrame(feat_dict, index=ordered.index).reindex(df.index)
    return features_df[feature_names], feature_names


def split_train_val_by_engine(
    train_df: pd.DataFrame,
    *,
    val_ratio: float = 0.2,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split C-MAPSS units deterministically by unit_id (zero unit overlap / zero leakage)."""
    if not 0.1 <= val_ratio <= 0.4:
        raise RulPredictorError("val_ratio must be between 0.10 and 0.40.")
    units = sorted(train_df["unit_id"].unique().tolist())
    if len(units) < 5:
        raise RulPredictorError("At least 5 engine units are required for engine-wise validation.")

    rng = np.random.default_rng(random_seed)
    shuffled = rng.permutation(units).tolist()
    val_count = max(1, round(len(units) * val_ratio))
    val_units = set(shuffled[:val_count])
    train_units = set(shuffled[val_count:])

    # Explicit invariant: disjoint unit sets
    assert val_units.isdisjoint(train_units)
    tr_split = train_df[train_df["unit_id"].isin(train_units)].copy().reset_index(drop=True)
    va_split = train_df[train_df["unit_id"].isin(val_units)].copy().reset_index(drop=True)
    return tr_split, va_split


def compute_rul_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> dict[str, Any]:
    """Compute MAE, RMSE, mean prediction error, error percentiles, and NASA PHM08 score."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    if len(yt) == 0 or len(yt) != len(yp):
        raise RulPredictorError("y_true and y_pred must be non-empty equal-length sequences.")

    errors = yp - yt  # negative = early/conservative, positive = late/optimistic
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    mean_err = float(np.mean(errors))
    std_err = float(np.std(errors, ddof=0))

    # Asymmetric PHM08 NASA RUL scoring function (penalizes late/optimistic errors more heavily)
    clipped_err = np.clip(errors, -200.0, 200.0)
    per_sample_score = np.where(
        clipped_err < 0.0,
        np.exp(-clipped_err / 13.0) - 1.0,
        np.exp(clipped_err / 10.0) - 1.0,
    )
    nasa_total = float(np.sum(per_sample_score))
    nasa_mean = float(np.mean(per_sample_score))

    return {
        "sample_count": len(yt),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "mean_prediction_error": round(mean_err, 3),
        "std_prediction_error": round(std_err, 3),
        "nasa_asymmetric_score": round(nasa_total, 2),
        "nasa_mean_score": round(nasa_mean, 3),
        "early_prediction_pct": round(100.0 * float(np.mean(errors < 0.0)), 1),
        "late_prediction_pct": round(100.0 * float(np.mean(errors > 0.0)), 1),
        "error_p10": round(float(np.percentile(errors, 10)), 2),
        "error_p50": round(float(np.percentile(errors, 50)), 2),
        "error_p90": round(float(np.percentile(errors, 90)), 2),
        "errors": [round(float(e), 3) for e in errors],
    }


def _build_regressor(model_type: str, random_seed: int) -> Any:
    """Instantiate candidate RUL regression estimator."""
    if model_type == "hist_gbr":
        return HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=6,
            learning_rate=0.05,
            random_state=random_seed,
        )
    if model_type == "random_forest":
        return RandomForestRegressor(
            n_estimators=60,
            max_depth=12,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=random_seed,
            n_jobs=-1,
        )
    raise RulPredictorError(
        f"Unsupported model_type '{model_type}'. Expected 'hist_gbr' or 'random_forest'."
    )


def _fit_and_score_candidate(
    *,
    model_type: str,
    x_tr_mat: np.ndarray,
    y_tr: np.ndarray,
    x_va_mat: np.ndarray,
    y_va: np.ndarray,
    x_te_last_mat: np.ndarray,
    y_te_last: np.ndarray,
    random_seed: int,
) -> dict[str, Any]:
    """Fit one regressor strictly on engine-separated train split and evaluate val + last test."""
    reg = _build_regressor(model_type, random_seed)
    reg.fit(x_tr_mat, y_tr)
    val_pred = np.clip(reg.predict(x_va_mat), 0.0, None)
    test_pred = np.clip(reg.predict(x_te_last_mat), 0.0, None)
    val_metrics = compute_rul_metrics(y_va, val_pred)
    test_metrics = compute_rul_metrics(y_te_last, test_pred)
    return {
        "model_type": model_type,
        "regressor": reg,
        "val_metrics": val_metrics,
        "test_last_metrics": test_metrics,
        "test_last_predictions": [round(float(p), 2) for p in test_pred],
    }


def train_and_evaluate_rul_models(
    *,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_unit_rul: dict[int, int],
    model_selection: str = "auto",
    window: int = 5,
    val_ratio: float = 0.2,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Train leakage-free C-MAPSS RUL regressors, compare candidates, and evaluate held-out units."""
    if model_selection not in {"auto", "hist_gbr", "random_forest"}:
        raise RulPredictorError("model_selection must be 'auto', 'hist_gbr', or 'random_forest'.")

    # Validate minimum cycle depth on trajectories (never predict from 1 isolated point)
    min_test_len = int(test_df.groupby("unit_id")["cycle"].count().min())
    if min_test_len < MIN_CYCLES_FOR_RUL:
        raise RulPredictorError(
            f"All trajectories must have at least {MIN_CYCLES_FOR_RUL} cycles (found {min_test_len})."
        )

    # 1. Engine-wise holdout split on training trajectories (zero engine overlap)
    tr_sub, va_sub = split_train_val_by_engine(
        train_df, val_ratio=val_ratio, random_seed=random_seed
    )
    active_sensors, dropped_sensors = select_informative_cmapss_sensors(tr_sub)

    x_tr_df, feature_names = build_cmapss_cycle_features(
        tr_sub, active_sensors=active_sensors, window=window
    )
    x_va_df, _ = build_cmapss_cycle_features(
        va_sub, active_sensors=active_sensors, window=window
    )
    x_full_tr_df, _ = build_cmapss_cycle_features(
        train_df, active_sensors=active_sensors, window=window
    )
    x_te_df, _ = build_cmapss_cycle_features(
        test_df, active_sensors=active_sensors, window=window
    )

    # Fit imputer + scaler strictly on engine-validation training split
    val_imputer = SimpleImputer(strategy="median")
    val_scaler = StandardScaler()
    x_tr_mat = val_scaler.fit_transform(val_imputer.fit_transform(x_tr_df))
    x_va_mat = val_scaler.transform(val_imputer.transform(x_va_df))

    # Extract last observed cycle index per held-out test engine cleanly
    te_last_idx = test_df.groupby("unit_id")["cycle"].idxmax().sort_index()
    te_last_units = test_df.loc[te_last_idx, "unit_id"].astype(int).tolist()
    te_last_cycles = test_df.loc[te_last_idx, "cycle"].astype(int).tolist()
    y_te_last = np.asarray([float(test_unit_rul[u]) for u in te_last_units], dtype=float)
    x_te_last_mat = val_scaler.transform(val_imputer.transform(x_te_df.loc[te_last_idx]))

    candidate_names = (
        ["hist_gbr", "random_forest"]
        if model_selection == "auto"
        else [model_selection]
    )
    candidates: list[dict[str, Any]] = []
    for m_name in candidate_names:
        candidates.append(
            _fit_and_score_candidate(
                model_type=m_name,
                x_tr_mat=x_tr_mat,
                y_tr=tr_sub["rul"].to_numpy(dtype=float),
                x_va_mat=x_va_mat,
                y_va=va_sub["rul"].to_numpy(dtype=float),
                x_te_last_mat=x_te_last_mat,
                y_te_last=y_te_last,
                random_seed=random_seed,
            )
        )

    # Select best model empirically by engine-validation RMSE (never peeking at test_FD001!)
    chosen = min(candidates, key=lambda c: c["val_metrics"]["rmse"])
    selected_model_type = chosen["model_type"]

    # Refit chosen model type strictly on all 100 training units before final test scoring
    final_imputer = SimpleImputer(strategy="median")
    final_scaler = StandardScaler()
    x_full_tr_mat = final_scaler.fit_transform(final_imputer.fit_transform(x_full_tr_df))
    x_te_all_mat = final_scaler.transform(final_imputer.transform(x_te_df))

    final_reg = _build_regressor(selected_model_type, random_seed)
    final_reg.fit(x_full_tr_mat, train_df["rul"].to_numpy(dtype=float))

    te_all_pred = np.clip(final_reg.predict(x_te_all_mat), 0.0, None)
    test_scored_df = test_df[["unit_id", "cycle", *active_sensors, "true_rul_raw", "true_rul_capped"]].copy()
    test_scored_df["predicted_rul"] = np.round(te_all_pred.astype(float), 2)

    last_preds = test_scored_df.loc[te_last_idx, "predicted_rul"].to_numpy(dtype=float)
    final_test_metrics = compute_rul_metrics(y_te_last, last_preds)

    unit_summary_rows = [
        {
            "unit_id": uid,
            "last_observed_cycle": cyc,
            "actual_rul": float(act),
            "predicted_rul": round(float(pred), 2),
            "error": round(float(pred - act), 2),
        }
        for uid, cyc, act, pred in zip(
            te_last_units, te_last_cycles, y_te_last.tolist(), last_preds.tolist(), strict=True
        )
    ]

    comparison_rows = [
        {
            "model_type": c["model_type"],
            "engine_val_mae": c["val_metrics"]["mae"],
            "engine_val_rmse": c["val_metrics"]["rmse"],
            "engine_val_nasa_score": c["val_metrics"]["nasa_asymmetric_score"],
            "selected_by_val_rmse": c["model_type"] == selected_model_type,
        }
        for c in candidates
    ]

    return {
        "selected_model_type": selected_model_type,
        "candidate_comparison": comparison_rows,
        "selected_val_metrics": chosen["val_metrics"],
        "final_test_metrics": final_test_metrics,
        "unit_summary_df": pd.DataFrame(unit_summary_rows),
        "test_scored_df": test_scored_df,
        "active_sensors": active_sensors,
        "dropped_sensors": dropped_sensors,
        "feature_names": feature_names,
        "train_unit_count": int(train_df["unit_id"].nunique()),
        "val_holdout_units": sorted(va_sub["unit_id"].unique().tolist()),
        "train_split_units": sorted(tr_sub["unit_id"].unique().tolist()),
        "disclaimer": RUL_DISCLAIMER,
    }
