"""Tests for dataset freshness classification and data quality metrics (Issue #10)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from src.services import monitoring_service
from src.utils.freshness import assess_data_quality, classify_freshness


def test_freshness_never_labels_historical_or_future_data_live() -> None:
    """Historical/old or future timestamps are STALE, never LIVE."""
    now = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
    assert classify_freshness(None, reference_time=now) == "NO DATA"
    assert classify_freshness(now - timedelta(minutes=10), reference_time=now) == "LIVE"
    assert classify_freshness(now - timedelta(hours=6), reference_time=now) == "RECENT"
    assert classify_freshness(now - timedelta(days=3), reference_time=now) == "STALE"
    assert classify_freshness(now + timedelta(hours=1), reference_time=now) == "STALE"


def test_assess_data_quality_missingness_gaps_out_of_order_and_flatlines() -> None:
    """Quality analyzer detects missingness, time gaps, out-of-order, and flatlines."""
    base = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    # 5-minute spacing except one 30-minute gap, one out-of-order row, and 5 flatline temps
    timestamps = [
        base,
        base + timedelta(minutes=5),
        base + timedelta(minutes=10),
        base + timedelta(minutes=15),
        base + timedelta(minutes=20),
        base + timedelta(minutes=50),  # 30-min gap (> 2.5 * 5 min)
        base + timedelta(minutes=45),  # out of order!
    ]
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "machine_id": ["M-101"] * 7,
            "temperature": [60.0, 60.0, 60.0, 60.0, 60.0, 65.0, None],
            "vibration": [2.0, 2.1, None, 2.3, 2.4, 2.5, 2.6],
        }
    )

    rep = assess_data_quality(
        df,
        flatline_window=5,
        reference_time=base + timedelta(days=10),
    )
    assert rep["total_rows"] == 7
    assert rep["freshness_status"] == "STALE"
    assert rep["out_of_order_count"] == 1
    assert rep["time_gap_count"] == 1
    # After sorting chronologically, +20m -> +45m is a 25-minute (1500s) gap
    assert rep["time_gaps"][0]["duration_seconds"] == 1500.0
    assert rep["flatline_count"] == 1
    assert rep["flatline_intervals"][0]["sensor"] == "temperature"
    assert rep["flatline_intervals"][0]["length"] == 5
    # 2 missing values out of 14 cells -> 14.29%
    assert rep["missingness_pct"] == 14.29
    assert len(rep["coverage_by_sensor"]) == 2


def test_machine_data_quality_service_on_seeded_db(temp_db_url: str) -> None:
    """Service computes stored data quality and coverage for seeded demo data."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    dq = monitoring_service.get_machine_data_quality("M-101", database_url=temp_db_url)
    assert dq["total_rows"] == 180
    assert dq["missingness_pct"] == 0.0
    assert dq["freshness_status"] == "STALE"
    assert len(dq["coverage_by_sensor"]) == 6
