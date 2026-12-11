"""Dataset freshness classification and sensor data-quality diagnostics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from src.config import LIVE_MAX_AGE_MINUTES, RECENT_MAX_AGE_HOURS, SENSOR_COLUMNS


def classify_freshness(
    latest_ts: datetime | None,
    *,
    reference_time: datetime | None = None,
) -> str:
    """Classify dataset freshness strictly as LIVE, RECENT, STALE, or NO DATA."""
    if latest_ts is None:
        return "NO DATA"
    now = reference_time or datetime.now(UTC)
    ts_utc = (
        latest_ts.replace(tzinfo=UTC)
        if latest_ts.tzinfo is None
        else latest_ts.astimezone(UTC)
    )
    age = now - ts_utc
    if age < timedelta(0):
        # Future-dated timestamps relative to clock are never labeled LIVE
        return "STALE"
    if age <= timedelta(minutes=LIVE_MAX_AGE_MINUTES):
        return "LIVE"
    if age <= timedelta(hours=RECENT_MAX_AGE_HOURS):
        return "RECENT"
    return "STALE"


def _detect_flatlines(
    timestamps: pd.Series,
    values: pd.Series,
    sensor_name: str,
    min_run: int,
) -> list[dict[str, Any]]:
    """Detect runs of >= min_run consecutive identical non-null readings."""
    intervals: list[dict[str, Any]] = []
    run_start_idx: int | None = None
    run_val: float | None = None
    run_len = 0

    for idx in range(len(values)):
        val = values.iloc[idx]
        if pd.isna(val):
            if run_len >= min_run and run_start_idx is not None:
                intervals.append(
                    {
                        "sensor": sensor_name,
                        "start": str(timestamps.iloc[run_start_idx]),
                        "end": str(timestamps.iloc[idx - 1]),
                        "length": run_len,
                    }
                )
            run_start_idx = None
            run_val = None
            run_len = 0
            continue

        f_val = float(val)
        if run_val is not None and abs(f_val - run_val) <= 1e-9:
            run_len += 1
        else:
            if run_len >= min_run and run_start_idx is not None:
                intervals.append(
                    {
                        "sensor": sensor_name,
                        "start": str(timestamps.iloc[run_start_idx]),
                        "end": str(timestamps.iloc[idx - 1]),
                        "length": run_len,
                    }
                )
            run_start_idx = idx
            run_val = f_val
            run_len = 1

    if run_len >= min_run and run_start_idx is not None:
        intervals.append(
            {
                "sensor": sensor_name,
                "start": str(timestamps.iloc[run_start_idx]),
                "end": str(timestamps.iloc[len(values) - 1]),
                "length": run_len,
            }
        )
    return intervals


def assess_data_quality(
    df: pd.DataFrame,
    *,
    flatline_window: int = 5,
    gap_multiplier: float = 2.5,
    reference_time: datetime | None = None,
) -> dict[str, Any]:
    """Compute missingness, gaps, out-of-order timestamps, flatlines, and coverage."""
    if df.empty:
        return {
            "total_rows": 0,
            "freshness_status": "NO DATA",
            "earliest_timestamp": None,
            "latest_timestamp": None,
            "missingness_pct": 0.0,
            "duplicate_timestamp_count": 0,
            "out_of_order_count": 0,
            "median_sampling_seconds": None,
            "time_gaps": [],
            "time_gap_count": 0,
            "flatline_intervals": [],
            "flatline_count": 0,
            "out_of_range_flagged_count": 0,
            "coverage_by_sensor": [],
        }

    ts_col = "timestamp_utc" if "timestamp_utc" in df.columns else "timestamp"
    parsed_ts = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    valid_ts_mask = parsed_ts.notna()
    working = df.loc[valid_ts_mask].copy()
    working["_ts"] = parsed_ts.loc[valid_ts_mask]

    if working.empty:
        return {
            "total_rows": len(df),
            "freshness_status": "NO DATA",
            "earliest_timestamp": None,
            "latest_timestamp": None,
            "missingness_pct": 100.0,
            "duplicate_timestamp_count": 0,
            "out_of_order_count": 0,
            "median_sampling_seconds": None,
            "time_gaps": [],
            "time_gap_count": 0,
            "flatline_intervals": [],
            "flatline_count": 0,
            "out_of_range_flagged_count": 0,
            "coverage_by_sensor": [],
        }

    # Check out-of-order timestamps in arrival order (per machine if present)
    out_of_order_count = 0
    if "machine_id" in working.columns:
        for _, grp in working.groupby("machine_id", sort=False):
            diffs = grp["_ts"].diff()
            out_of_order_count += int((diffs < pd.Timedelta(0)).sum())
    else:
        diffs = working["_ts"].diff()
        out_of_order_count = int((diffs < pd.Timedelta(0)).sum())

    # Duplicate timestamps (per machine + channel if present)
    dup_subset = ["_ts"]
    if "machine_id" in working.columns:
        dup_subset.insert(0, "machine_id")
    if "device_channel" in working.columns:
        dup_subset.append("device_channel")
    duplicate_timestamp_count = int(working.duplicated(subset=dup_subset).sum())

    # Sort chronologically for gap & flatline checks
    sort_cols = ["machine_id", "_ts"] if "machine_id" in working.columns else ["_ts"]
    ordered = working.sort_values(sort_cols).reset_index(drop=True)

    # Sampling interval & time gap detection
    positive_deltas: list[float] = []
    raw_gaps: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
    if "machine_id" in ordered.columns:
        groups = [grp for _, grp in ordered.groupby("machine_id", sort=False)]
    else:
        groups = [ordered]

    for grp in groups:
        grp_ts = grp["_ts"].reset_index(drop=True)
        for idx in range(1, len(grp_ts)):
            delta_s = (grp_ts.iloc[idx] - grp_ts.iloc[idx - 1]).total_seconds()
            if delta_s > 0:
                positive_deltas.append(delta_s)
                raw_gaps.append((grp_ts.iloc[idx - 1], grp_ts.iloc[idx], delta_s))

    median_sampling_seconds = (
        float(pd.Series(positive_deltas).median()) if positive_deltas else None
    )
    time_gaps: list[dict[str, Any]] = []
    if median_sampling_seconds is not None and median_sampling_seconds > 0:
        threshold_s = median_sampling_seconds * gap_multiplier
        for start_t, end_t, delta_s in raw_gaps:
            if delta_s > threshold_s:
                time_gaps.append(
                    {
                        "start": start_t.isoformat(),
                        "end": end_t.isoformat(),
                        "duration_seconds": round(delta_s, 1),
                    }
                )

    # Missingness and coverage across sensors
    present_sensors = [s for s in SENSOR_COLUMNS if s in ordered.columns]
    coverage_by_sensor: list[dict[str, Any]] = []
    total_cells = len(ordered) * len(present_sensors)
    total_missing = 0
    flatline_intervals: list[dict[str, Any]] = []

    for sensor in present_sensors:
        missing_count = int(ordered[sensor].isna().sum())
        total_missing += missing_count
        non_null = len(ordered) - missing_count
        cov_pct = round(100.0 * non_null / len(ordered), 2)
        miss_pct = round(100.0 * missing_count / len(ordered), 2)
        coverage_by_sensor.append(
            {
                "sensor": sensor,
                "non_null_rows": non_null,
                "coverage_pct": cov_pct,
                "missing_pct": miss_pct,
            }
        )
        for grp in groups:
            flatline_intervals.extend(
                _detect_flatlines(
                    grp["_ts"], grp[sensor], sensor_name=sensor, min_run=flatline_window
                )
            )

    missingness_pct = (
        round(100.0 * total_missing / total_cells, 2) if total_cells > 0 else 0.0
    )

    earliest_ts = ordered["_ts"].min().to_pydatetime()
    latest_ts = ordered["_ts"].max().to_pydatetime()
    flagged_count = (
        int((ordered["quality_flag"] == "flagged").sum())
        if "quality_flag" in ordered.columns
        else 0
    )

    return {
        "total_rows": len(df),
        "freshness_status": classify_freshness(
            latest_ts, reference_time=reference_time
        ),
        "earliest_timestamp": earliest_ts,
        "latest_timestamp": latest_ts,
        "missingness_pct": missingness_pct,
        "duplicate_timestamp_count": duplicate_timestamp_count,
        "out_of_order_count": out_of_order_count,
        "median_sampling_seconds": (
            round(median_sampling_seconds, 2)
            if median_sampling_seconds is not None
            else None
        ),
        "time_gaps": time_gaps,
        "time_gap_count": len(time_gaps),
        "flatline_intervals": flatline_intervals,
        "flatline_count": len(flatline_intervals),
        "out_of_range_flagged_count": flagged_count,
        "coverage_by_sensor": coverage_by_sensor,
    }
