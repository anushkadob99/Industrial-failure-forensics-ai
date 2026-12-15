"""Leakage-free time-series preprocessing and past-only feature engineering."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.config import SENSOR_COLUMNS


class PreprocessingError(ValueError):
    """Raised when preprocessing inputs are empty, invalid, or leak future data."""


def ensure_chronological_order(df: pd.DataFrame) -> pd.DataFrame:
    """Parse timestamps to UTC and sort chronologically by machine and timestamp."""
    if df.empty:
        raise PreprocessingError("Input DataFrame is empty.")
    if "timestamp" not in df.columns:
        raise PreprocessingError("Input DataFrame must contain 'timestamp'.")

    ordered = df.copy()
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True, errors="coerce")
    if ordered["timestamp"].isna().any():
        raise PreprocessingError("Input DataFrame contains invalid timestamps.")

    sort_cols = (
        ["machine_id", "timestamp"]
        if "machine_id" in ordered.columns
        else ["timestamp"]
    )
    return ordered.sort_values(sort_cols).reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    *,
    split_time: datetime | None = None,
    train_ratio: float = 0.6,
    gap_minutes: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically so earlier rows form baseline/train and later rows test."""
    ordered = ensure_chronological_order(df)
    if split_time is not None:
        cutoff = (
            split_time.replace(tzinfo=UTC)
            if split_time.tzinfo is None
            else split_time.astimezone(UTC)
        )
        baseline_df = ordered[ordered["timestamp"] <= cutoff].copy()
        eval_cutoff = cutoff + pd.Timedelta(minutes=max(0, gap_minutes))
        eval_df = ordered[ordered["timestamp"] > eval_cutoff].copy()
    else:
        if not 0.1 <= train_ratio <= 0.9:
            raise PreprocessingError("train_ratio must be between 0.1 and 0.9.")
        split_idx = int(len(ordered) * train_ratio)
        if split_idx <= 0 or split_idx >= len(ordered):
            raise PreprocessingError("Dataset too small for chronological split.")
        cutoff = ordered["timestamp"].iloc[split_idx - 1]
        baseline_df = ordered.iloc[:split_idx].copy()
        eval_cutoff = cutoff + pd.Timedelta(minutes=max(0, gap_minutes))
        eval_df = ordered[ordered["timestamp"] > eval_cutoff].copy()

    return baseline_df.reset_index(drop=True), eval_df.reset_index(drop=True)


def build_past_only_features(
    df: pd.DataFrame,
    *,
    sensor_cols: tuple[str, ...] | list[str] = SENSOR_COLUMNS,
    window: int = 6,
) -> tuple[pd.DataFrame, list[str]]:
    """Build sensor, lag-1 delta, and backward rolling mean/std features.

    All rolling windows and differences depend strictly on current and past rows
    (never future rows).
    """
    if window < 2:
        raise PreprocessingError("Rolling window must be at least 2.")

    ordered = ensure_chronological_order(df)
    active_sensors = [
        c for c in sensor_cols if c in ordered.columns and ordered[c].notna().any()
    ]
    if not active_sensors:
        raise PreprocessingError("No valid numeric sensor columns available.")

    feature_dict: dict[str, pd.Series] = {}
    feature_names: list[str] = []

    for col in active_sensors:
        series = pd.to_numeric(ordered[col], errors="coerce").astype(float)
        feature_dict[col] = series
        feature_names.append(col)

        # Past-only rolling mean & std (computed strictly backward)
        roll_mean = series.rolling(window=window, min_periods=1).mean()
        roll_std = series.rolling(window=window, min_periods=1).std().fillna(0.0)
        lag_delta = series - series.shift(1)
        lag_delta = lag_delta.fillna(0.0)

        mean_name = f"{col}_roll_mean_{window}"
        std_name = f"{col}_roll_std_{window}"
        delta_name = f"{col}_delta_1"

        feature_dict[mean_name] = roll_mean
        feature_dict[std_name] = roll_std
        feature_dict[delta_name] = lag_delta
        feature_names.extend([mean_name, std_name, delta_name])

    return pd.DataFrame(feature_dict, index=ordered.index), feature_names


class BaselinePreprocessor:
    """Imputer + scaler fitted strictly on baseline/training data only."""

    def __init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.feature_names: list[str] = []
        self.is_fitted: bool = False

    def fit(self, features_df: pd.DataFrame) -> BaselinePreprocessor:
        """Fit median imputer and standard scaler on baseline rows only."""
        if features_df.empty:
            raise PreprocessingError("Cannot fit preprocessor on empty baseline.")
        self.feature_names = list(features_df.columns)
        imputed = self.imputer.fit_transform(features_df[self.feature_names])
        self.scaler.fit(imputed)
        self.is_fitted = True
        return self

    def transform(self, features_df: pd.DataFrame) -> np.ndarray:
        """Transform evaluation rows using parameters learned from baseline."""
        if not self.is_fitted:
            raise PreprocessingError("BaselinePreprocessor must be fitted first.")
        aligned = features_df.reindex(columns=self.feature_names)
        imputed = self.imputer.transform(aligned)
        return self.scaler.transform(imputed)

    def fit_transform(self, features_df: pd.DataFrame) -> np.ndarray:
        """Fit on baseline and return transformed baseline matrix."""
        self.fit(features_df)
        return self.transform(features_df)

    def metadata(self) -> dict[str, Any]:
        """Return serializable preprocessing statistics for auditability."""
        if not self.is_fitted:
            return {"is_fitted": False}
        return {
            "is_fitted": True,
            "feature_names": self.feature_names,
            "scaler_mean": [round(float(x), 4) for x in self.scaler.mean_],
            "scaler_scale": [round(float(x), 4) for x in self.scaler.scale_],
        }


def inspect_dataset_preprocessing(
    df: pd.DataFrame,
    *,
    feature_cols: Sequence[str] | None = None,
    subset_key_cols: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Audit missingness, duplicates, and constant columns without mutating input."""
    if df.empty:
        raise PreprocessingError("Cannot inspect preprocessing on an empty DataFrame.")

    cols_to_check = (
        [c for c in feature_cols if c in df.columns]
        if feature_cols is not None
        else list(df.columns)
    )
    missing_by_col = {col: int(df[col].isna().sum()) for col in cols_to_check}
    total_missing = int(sum(missing_by_col.values()))

    key_cols = (
        [c for c in subset_key_cols if c in df.columns]
        if subset_key_cols is not None
        else None
    )
    duplicate_count = (
        int(df.duplicated(subset=key_cols).sum())
        if key_cols
        else int(df.duplicated().sum())
    )

    constant_cols: list[str] = []
    for col in cols_to_check:
        non_null = df[col].dropna()
        if len(non_null) == 0 or non_null.nunique() <= 1:
            constant_cols.append(col)

    return {
        "total_rows": len(df),
        "feature_columns_checked": cols_to_check,
        "missing_values_by_column": missing_by_col,
        "total_missing_cells": total_missing,
        "duplicate_rows": duplicate_count,
        "constant_columns": constant_cols,
    }


def deduplicate_rows(
    df: pd.DataFrame,
    *,
    subset_cols: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Deterministically drop duplicate rows while keeping first occurrence."""
    if df.empty:
        return df.copy(), 0
    valid_subset = (
        [c for c in subset_cols if c in df.columns]
        if subset_cols is not None
        else None
    )
    deduped = df.drop_duplicates(
        subset=valid_subset if valid_subset else None,
        keep="first",
    ).reset_index(drop=True)
    removed = int(len(df) - len(deduped))
    return deduped, removed


def select_informative_features(
    train_df: pd.DataFrame,
    candidate_cols: Sequence[str],
    *,
    min_std: float = 1e-9,
) -> tuple[list[str], list[dict[str, str]]]:
    """Select informative numeric features strictly from training rows (leakage-free)."""
    if train_df.empty:
        raise PreprocessingError("Cannot select features on empty training DataFrame.")

    selected: list[str] = []
    dropped: list[dict[str, str]] = []
    for col in candidate_cols:
        if col not in train_df.columns:
            dropped.append({"feature": col, "reason": "column missing from dataset"})
            continue
        series = pd.to_numeric(train_df[col], errors="coerce").dropna()
        if series.empty:
            dropped.append({"feature": col, "reason": "all values missing/non-numeric in train"})
            continue
        std_val = float(series.std(ddof=0))
        if std_val <= min_std:
            dropped.append(
                {"feature": col, "reason": f"near-constant in train (std={std_val:.3e})"}
            )
            continue
        selected.append(col)

    if not selected:
        raise PreprocessingError("Feature selection left zero informative numeric columns.")
    return selected, dropped


def analyze_training_outliers(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    iqr_multiplier: float = 1.5,
) -> dict[str, Any]:
    """Compute Tukey IQR outlier counts strictly on training rows (never test rows)."""
    if train_df.empty:
        raise PreprocessingError("Cannot analyze outliers on empty training DataFrame.")
    if iqr_multiplier <= 0:
        raise PreprocessingError("iqr_multiplier must be positive.")

    per_feature: list[dict[str, Any]] = []
    total_flagged_cells = 0
    for col in feature_cols:
        if col not in train_df.columns:
            continue
        series = pd.to_numeric(train_df[col], errors="coerce").dropna().astype(float)
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        outliers = int(((series < lower) | (series > upper)).sum()) if iqr > 0 else 0
        total_flagged_cells += outliers
        per_feature.append(
            {
                "feature": col,
                "train_non_null": len(series),
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "lower_fence": round(lower, 4),
                "upper_fence": round(upper, 4),
                "outlier_count": outliers,
                "outlier_pct": round(100.0 * outliers / len(series), 2),
            }
        )

    return {
        "method": "tukey_iqr_train_only",
        "iqr_multiplier": float(iqr_multiplier),
        "train_row_count": len(train_df),
        "total_outlier_cells": total_flagged_cells,
        "per_feature": per_feature,
    }
