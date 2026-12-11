"""Time-aware Random Forest fault classifier with provenance and leakage guards."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config import (
    CLASSIFIER_UNCERTAIN_THRESHOLD,
    DEFAULT_RANDOM_SEED,
    SENSOR_COLUMNS,
)
from src.ml.preprocessing import (
    BaselinePreprocessor,
    PreprocessingError,
    build_past_only_features,
    ensure_chronological_order,
)


class FaultClassifierError(ValueError):
    """Raised when labelled data, provenance, or chronological split is invalid."""


@dataclass
class FaultClassificationOutput:
    """Trained time-aware Random Forest classifier and unseen test predictions."""

    model: RandomForestClassifier
    preprocessor: BaselinePreprocessor
    feature_names: list[str]
    classes: list[str]
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    y_true: list[str]
    y_pred: list[str]
    y_proba: np.ndarray
    confidence: np.ndarray
    gated_pred: list[str]
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    gap_minutes: int
    random_seed: int
    provenance: str
    is_synthetic_only: bool
    confidence_threshold: float
    model_version: str = "rf-1.0"


def _build_grouped_features(
    df: pd.DataFrame,
    *,
    sensor_cols: tuple[str, ...],
    window: int,
) -> pd.DataFrame:
    """Compute past-only rolling/lag features separately per machine."""
    if "machine_id" not in df.columns:
        feats, _ = build_past_only_features(
            df, sensor_cols=sensor_cols, window=window
        )
        return feats

    parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("machine_id", sort=False):
        feats, _ = build_past_only_features(
            grp, sensor_cols=sensor_cols, window=window
        )
        feats.index = grp.index
        parts.append(feats)
    return pd.concat(parts).sort_index()


def train_time_aware_fault_classifier(
    df: pd.DataFrame,
    *,
    provenance: str,
    is_synthetic_only: bool = True,
    split_time: datetime | None = None,
    train_ratio: float = 0.85,
    gap_minutes: int = 0,
    window: int = 6,
    random_seed: int = DEFAULT_RANDOM_SEED,
    confidence_threshold: float = CLASSIFIER_UNCERTAIN_THRESHOLD,
    min_train_rows: int = 20,
    min_test_rows: int = 10,
) -> FaultClassificationOutput:
    """Train RandomForestClassifier on earlier labelled data and evaluate later."""
    if not provenance or not provenance.strip():
        raise FaultClassifierError(
            "Label provenance must be documented before training a fault classifier."
        )
    if df.empty or "failure_label" not in df.columns:
        raise FaultClassifierError(
            "Dataset must contain non-empty rows with a 'failure_label' column."
        )

    labelled = df[
        df["failure_label"].notna() & (df["failure_label"].astype(str).str.strip() != "")
    ].copy()
    if len(labelled) < (min_train_rows + min_test_rows):
        raise FaultClassifierError(
            f"At least {min_train_rows + min_test_rows} labelled rows are required "
            f"(found {len(labelled)})."
        )

    try:
        ordered = ensure_chronological_order(labelled)
    except PreprocessingError as exc:
        raise FaultClassifierError(str(exc)) from exc

    # Sort globally by timestamp across all machines so train_max < test_min strictly
    ordered_by_time = ordered.sort_values("timestamp").reset_index(drop=True)
    if split_time is not None:
        cutoff = pd.Timestamp(split_time)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")
        else:
            cutoff = cutoff.tz_convert("UTC")
    else:
        if not 0.2 <= train_ratio <= 0.95:
            raise FaultClassifierError("train_ratio must be between 0.2 and 0.95.")
        unique_ts = ordered_by_time["timestamp"].drop_duplicates().reset_index(drop=True)
        cutoff_idx = max(0, min(len(unique_ts) - 2, int(len(unique_ts) * train_ratio) - 1))
        cutoff = unique_ts.iloc[cutoff_idx]

    eval_cutoff = cutoff + pd.Timedelta(minutes=max(0, gap_minutes))
    train_df = ordered_by_time[ordered_by_time["timestamp"] <= cutoff].copy()
    test_df = ordered_by_time[ordered_by_time["timestamp"] > eval_cutoff].copy()

    if len(train_df) < min_train_rows or len(test_df) < min_test_rows:
        raise FaultClassifierError(
            f"Time-aware split yielded {len(train_df)} train and {len(test_df)} test rows; "
            "adjust split window or provide more labelled history."
        )
    if train_df["timestamp"].max() >= test_df["timestamp"].min():
        raise FaultClassifierError(
            "Chronological split violation: training timestamps must precede test."
        )

    y_train = train_df["failure_label"].astype(str).str.strip().tolist()
    if len(set(y_train)) < 2:
        raise FaultClassifierError(
            "Training window must contain at least 2 distinct failure classes."
        )

    active_sensors = tuple(
        c for c in SENSOR_COLUMNS if c in train_df.columns and train_df[c].notna().any()
    )
    if not active_sensors:
        raise FaultClassifierError("No valid numeric sensor columns available.")

    # Compute features independently on train vs test to eliminate future leakage
    train_sorted = train_df.sort_values(
        ["machine_id", "timestamp"] if "machine_id" in train_df.columns else ["timestamp"]
    ).reset_index(drop=True)
    test_sorted = test_df.sort_values(
        ["machine_id", "timestamp"] if "machine_id" in test_df.columns else ["timestamp"]
    ).reset_index(drop=True)

    try:
        x_train_df = _build_grouped_features(
            train_sorted, sensor_cols=active_sensors, window=window
        )
        x_test_df = _build_grouped_features(
            test_sorted, sensor_cols=active_sensors, window=window
        )
    except PreprocessingError as exc:
        raise FaultClassifierError(str(exc)) from exc

    preprocessor = BaselinePreprocessor()
    x_train = preprocessor.fit_transform(x_train_df)
    x_test = preprocessor.transform(x_test_df)

    model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=random_seed,
    )
    model.fit(x_train, train_sorted["failure_label"].astype(str).str.strip())

    y_pred = [str(lbl) for lbl in model.predict(x_test)]
    y_proba = model.predict_proba(x_test)
    confidence = y_proba.max(axis=1)
    gated_pred = [
        pred if float(conf) >= confidence_threshold else "uncertain"
        for pred, conf in zip(y_pred, confidence, strict=True)
    ]

    return FaultClassificationOutput(
        model=model,
        preprocessor=preprocessor,
        feature_names=list(x_train_df.columns),
        classes=[str(c) for c in model.classes_],
        train_df=train_sorted,
        test_df=test_sorted,
        y_true=test_sorted["failure_label"].astype(str).str.strip().tolist(),
        y_pred=y_pred,
        y_proba=y_proba,
        confidence=confidence,
        gated_pred=gated_pred,
        train_start=train_sorted["timestamp"].min().to_pydatetime(),
        train_end=train_sorted["timestamp"].max().to_pydatetime(),
        test_start=test_sorted["timestamp"].min().to_pydatetime(),
        test_end=test_sorted["timestamp"].max().to_pydatetime(),
        gap_minutes=gap_minutes,
        random_seed=random_seed,
        provenance=provenance.strip(),
        is_synthetic_only=is_synthetic_only,
        confidence_threshold=confidence_threshold,
    )


def predict_with_confidence(
    model: RandomForestClassifier,
    preprocessor: BaselinePreprocessor,
    df: pd.DataFrame,
    *,
    window: int = 6,
    confidence_threshold: float = CLASSIFIER_UNCERTAIN_THRESHOLD,
) -> pd.DataFrame:
    """Predict fault classes and mark low-confidence rows as 'uncertain'."""
    ordered = ensure_chronological_order(df)
    active_sensors = tuple(
        c for c in SENSOR_COLUMNS if c in ordered.columns and ordered[c].notna().any()
    )
    feats = _build_grouped_features(ordered, sensor_cols=active_sensors, window=window)
    x_mat = preprocessor.transform(feats)
    raw_pred = [str(lbl) for lbl in model.predict(x_mat)]
    proba = model.predict_proba(x_mat)
    conf = proba.max(axis=1)
    gated = [
        pred if float(c) >= confidence_threshold else "uncertain"
        for pred, c in zip(raw_pred, conf, strict=True)
    ]
    out = ordered.copy()
    out["predicted_fault"] = raw_pred
    out["confidence"] = np.round(conf.astype(float), 4)
    out["gated_prediction"] = gated
    return out
