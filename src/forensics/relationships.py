"""Module K: Exploratory sensor correlation and lagged cross-correlation analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import SENSOR_COLUMNS

DEFAULT_MIN_SAMPLES = 15
VALID_CORRELATION_METHODS: tuple[str, ...] = ("pearson", "spearman")
CAUSATION_WARNING = (
    "Exploratory analysis only: correlation and lead-lag patterns may reflect shared "
    "machine load, operating modes, or control loops and do NOT prove physical causation."
)


def _pair_corr(x: pd.Series, y: pd.Series, method: str) -> float | None:
    """Compute Pearson or Spearman correlation safely for two aligned numeric series."""
    aligned = pd.concat([x, y], axis=1).dropna()
    if len(aligned) < 3:
        return None
    s1 = aligned.iloc[:, 0].astype(float)
    s2 = aligned.iloc[:, 1].astype(float)
    if np.isclose(float(s1.std(ddof=0)), 0.0) or np.isclose(float(s2.std(ddof=0)), 0.0):
        return None
    val = float(s1.corr(s2, method=method))
    if np.isnan(val):
        return None
    return round(val, 4)


def compute_sensor_relationships(
    readings_df: pd.DataFrame,
    *,
    sensor_a: str = "vibration",
    sensor_b: str = "temperature",
    method: str = "pearson",
    max_lag: int = 6,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> dict[str, Any]:
    """Compute correlation matrix and lagged cross-correlation with minimum-sample guards."""
    method_norm = method.strip().lower()
    if method_norm not in VALID_CORRELATION_METHODS:
        raise ValueError(
            f"Unsupported correlation method '{method}'. Use one of {VALID_CORRELATION_METHODS}."
        )
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative.")
    if min_samples < 5:
        raise ValueError("min_samples must be at least 5.")

    available_sensors = [
        col
        for col in SENSOR_COLUMNS
        if col in readings_df.columns
        and int(pd.to_numeric(readings_df[col], errors="coerce").notna().sum()) > 0
    ]

    if readings_df.empty or len(available_sensors) < 2:
        return {
            "sufficient_data": False,
            "sample_count": len(readings_df),
            "min_samples": min_samples,
            "method": method_norm,
            "available_sensors": available_sensors,
            "matrix": pd.DataFrame(),
            "lag_results": [],
            "peak_lag": None,
            "warning": (
                f"At least 2 populated sensors and {min_samples} observations are required "
                f"(found {len(readings_df)} rows and {len(available_sensors)} sensors)."
            ),
            "causation_warning": CAUSATION_WARNING,
        }

    ordered = readings_df.copy()
    if "timestamp" in ordered.columns:
        ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True, errors="coerce")
        ordered = ordered.sort_values("timestamp").reset_index(drop=True)

    numeric_df = pd.DataFrame(index=ordered.index)
    for col in available_sensors:
        numeric_df[col] = pd.to_numeric(ordered[col], errors="coerce")

    valid_rows = int(numeric_df.dropna(how="all").shape[0])
    if valid_rows < min_samples:
        return {
            "sufficient_data": False,
            "sample_count": valid_rows,
            "min_samples": min_samples,
            "method": method_norm,
            "available_sensors": available_sensors,
            "matrix": pd.DataFrame(),
            "lag_results": [],
            "peak_lag": None,
            "warning": (
                f"Insufficient observations ({valid_rows} valid rows < minimum {min_samples}). "
                "Expand the incident window before interpreting correlations."
            ),
            "causation_warning": CAUSATION_WARNING,
        }

    if sensor_a not in available_sensors or sensor_b not in available_sensors:
        raise ValueError(
            f"Selected sensors ({sensor_a}, {sensor_b}) must exist in {available_sensors}."
        )

    # Pairwise correlation matrix requiring at least min_samples per pair
    matrix = pd.DataFrame(
        np.nan, index=available_sensors, columns=available_sensors, dtype=float
    )
    constant_sensors = [
        col
        for col in available_sensors
        if np.isclose(float(numeric_df[col].dropna().std(ddof=0)), 0.0)
    ]
    for c1 in available_sensors:
        for c2 in available_sensors:
            if c1 == c2:
                matrix.loc[c1, c2] = 1.0 if c1 not in constant_sensors else np.nan
            else:
                pair_df = numeric_df[[c1, c2]].dropna()
                if len(pair_df) >= min_samples:
                    corr_val = _pair_corr(pair_df[c1], pair_df[c2], method_norm)
                    if corr_val is not None:
                        matrix.loc[c1, c2] = corr_val

    # Lagged cross-correlation: positive lag k aligns sensor_a(t - k) with sensor_b(t)
    # so peak at k > 0 indicates changes in sensor_a precede sensor_b by k steps.
    pair_clean = numeric_df[[sensor_a, sensor_b]]
    valid_pair_count = int(pair_clean.dropna().shape[0])
    min_lag_overlap = max(5, min_samples // 2)
    lag_results: list[dict[str, Any]] = []
    if valid_pair_count >= min_samples:
        for lag in range(-max_lag, max_lag + 1):
            shifted_a = pair_clean[sensor_a].shift(lag)
            aligned = pd.concat([shifted_a, pair_clean[sensor_b]], axis=1).dropna()
            if len(aligned) < min_lag_overlap:
                continue
            corr_val = _pair_corr(aligned.iloc[:, 0], aligned.iloc[:, 1], method_norm)
            if corr_val is not None:
                if lag > 0:
                    interpretation = f"{sensor_a} leads {sensor_b} by {lag} step(s)"
                elif lag < 0:
                    interpretation = f"{sensor_b} leads {sensor_a} by {abs(lag)} step(s)"
                else:
                    interpretation = "Coincident (lag 0)"
                lag_results.append(
                    {
                        "lag": lag,
                        "correlation": corr_val,
                        "abs_correlation": round(abs(corr_val), 4),
                        "sample_count": len(aligned),
                        "interpretation": interpretation,
                    }
                )

    peak_lag = (
        max(lag_results, key=lambda item: item["abs_correlation"])
        if lag_results
        else None
    )

    warnings_list: list[str] = []
    if constant_sensors:
        warnings_list.append(
            f"Constant/zero-variance sensor(s) excluded from correlation: {', '.join(constant_sensors)}."
        )
    if valid_pair_count < min_samples:
        warnings_list.append(
            f"Pair ({sensor_a}, {sensor_b}) has only {valid_pair_count} co-occurring samples "
            f"(minimum {min_samples})."
        )
    elif not lag_results:
        warnings_list.append(
            f"Unable to compute lagged correlation for ({sensor_a}, {sensor_b}); "
            "at least one sensor has zero variance or insufficient lag overlap."
        )

    return {
        "sufficient_data": True,
        "sample_count": valid_rows,
        "min_samples": min_samples,
        "method": method_norm,
        "sensor_a": sensor_a,
        "sensor_b": sensor_b,
        "available_sensors": available_sensors,
        "matrix": matrix,
        "lag_results": lag_results,
        "peak_lag": peak_lag,
        "warning": " ".join(warnings_list) if warnings_list else None,
        "causation_warning": CAUSATION_WARNING,
    }


__all__ = [
    "CAUSATION_WARNING",
    "DEFAULT_MIN_SAMPLES",
    "VALID_CORRELATION_METHODS",
    "compute_sensor_relationships",
]
