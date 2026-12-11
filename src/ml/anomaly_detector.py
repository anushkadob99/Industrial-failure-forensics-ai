"""Chronological Isolation Forest anomaly detector (no future-data leakage)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.config import DEFAULT_RANDOM_SEED, ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS
from src.ml.preprocessing import (
    BaselinePreprocessor,
    PreprocessingError,
    build_past_only_features,
    chronological_split,
)


class AnomalyDetectorError(ValueError):
    """Raised when baseline/evaluation windows or parameters are invalid."""


@dataclass
class AnomalyDetectionOutput:
    """Structured Isolation Forest result with baseline and threshold context."""

    model: IsolationForest
    preprocessor: BaselinePreprocessor
    scored_df: pd.DataFrame
    feature_names: list[str]
    train_start: datetime
    train_end: datetime
    eval_start: datetime
    eval_end: datetime
    baseline_count: int
    evaluated_count: int
    anomaly_count: int
    threshold_exceedance_count: int
    contamination: float
    score_threshold: float
    random_seed: int
    model_version: str = "iforest-1.0"


def evaluate_engineering_thresholds(
    df: pd.DataFrame,
    *,
    sensor_config: dict[str, Any] | None = None,
) -> pd.Series:
    """Return human-readable illustrative threshold exceedance reasons per row."""
    reasons: list[str] = []
    cfg = sensor_config or {}

    for _, row in df.iterrows():
        row_hits: list[str] = []
        for sensor in SENSOR_COLUMNS:
            if sensor not in df.columns or pd.isna(row[sensor]):
                continue
            val = float(row[sensor])
            spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
            entry = cfg.get(sensor, {}) if isinstance(cfg.get(sensor), dict) else {}
            warn_high = entry.get("warn_high", spec.warn_high)
            warn_low = entry.get("warn_low", spec.warn_low)
            unit = entry.get("unit", spec.unit)
            if warn_high is not None and float(warn_high) > 0 and val > float(warn_high):
                row_hits.append(f"{sensor}={val:.2f} > {float(warn_high):.2f} {unit}")
            if warn_low is not None and float(warn_low) > 0 and val < float(warn_low):
                row_hits.append(f"{sensor}={val:.2f} < {float(warn_low):.2f} {unit}")
        reasons.append("; ".join(row_hits))
    return pd.Series(reasons, index=df.index)


def run_chronological_isolation_forest(
    df: pd.DataFrame,
    *,
    split_time: datetime | None = None,
    train_ratio: float = 0.5,
    contamination: float = 0.05,
    random_seed: int = DEFAULT_RANDOM_SEED,
    window: int = 6,
    min_baseline_rows: int = 15,
    score_threshold: float = 0.0,
    sensor_config: dict[str, Any] | None = None,
) -> AnomalyDetectionOutput:
    """Fit IsolationForest strictly on earlier baseline rows and score later rows."""
    if not 0.005 <= contamination <= 0.5:
        raise AnomalyDetectorError("contamination must be between 0.005 and 0.5.")

    try:
        baseline_df, eval_df = chronological_split(
            df, split_time=split_time, train_ratio=train_ratio
        )
    except PreprocessingError as exc:
        raise AnomalyDetectorError(str(exc)) from exc

    if len(baseline_df) < min_baseline_rows:
        raise AnomalyDetectorError(
            f"Baseline window has {len(baseline_df)} rows, but at least "
            f"{min_baseline_rows} baseline rows are required."
        )
    if eval_df.empty:
        raise AnomalyDetectorError(
            "Evaluation window after baseline cutoff is empty. Choose an earlier cutoff."
        )

    # Strict chronological invariant
    if eval_df["timestamp"].min() <= baseline_df["timestamp"].max():
        raise AnomalyDetectorError(
            "Evaluation timestamps must be strictly later than baseline timestamps."
        )

    # Build past-only features independently so future eval rows never touch baseline
    try:
        base_features, feature_names = build_past_only_features(
            baseline_df, window=window
        )
        eval_features, _ = build_past_only_features(
            eval_df,
            sensor_cols=tuple(
                c for c in SENSOR_COLUMNS if c in baseline_df.columns and baseline_df[c].notna().any()
            ),
            window=window,
        )
    except PreprocessingError as exc:
        raise AnomalyDetectorError(str(exc)) from exc

    preprocessor = BaselinePreprocessor()
    x_train = preprocessor.fit_transform(base_features)
    x_eval = preprocessor.transform(eval_features)

    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=random_seed,
    )
    model.fit(x_train)

    scores = model.decision_function(x_eval)
    is_anomaly = scores < score_threshold

    scored_df = eval_df.copy()
    scored_df["anomaly_score"] = np.round(scores.astype(float), 6)
    scored_df["is_anomaly"] = is_anomaly.astype(bool)
    scored_df["threshold_exceedances"] = evaluate_engineering_thresholds(
        scored_df, sensor_config=sensor_config
    )
    scored_df["has_threshold_exceedance"] = scored_df["threshold_exceedances"] != ""

    return AnomalyDetectionOutput(
        model=model,
        preprocessor=preprocessor,
        scored_df=scored_df,
        feature_names=feature_names,
        train_start=baseline_df["timestamp"].min().to_pydatetime(),
        train_end=baseline_df["timestamp"].max().to_pydatetime(),
        eval_start=eval_df["timestamp"].min().to_pydatetime(),
        eval_end=eval_df["timestamp"].max().to_pydatetime(),
        baseline_count=len(baseline_df),
        evaluated_count=len(scored_df),
        anomaly_count=int(is_anomaly.sum()),
        threshold_exceedance_count=int(scored_df["has_threshold_exceedance"].sum()),
        contamination=contamination,
        score_threshold=score_threshold,
        random_seed=random_seed,
    )
