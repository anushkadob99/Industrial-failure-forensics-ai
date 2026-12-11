"""Structured forensic evidence extraction for failure investigations."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS

VALID_EVIDENCE_TYPES: tuple[str, ...] = (
    "sensor_threshold",
    "anomaly",
    "classifier",
    "manual_note",
    "timeline_event",
)
VALID_EVIDENCE_STANCES: tuple[str, ...] = (
    "supporting",
    "contradicting",
    "missing",
    "context",
)


def extract_threshold_evidence(
    readings_df: pd.DataFrame,
    *,
    sensor_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract structured threshold-exceedance evidence items from readings."""
    if readings_df.empty:
        return []
    cfg = sensor_config or {}
    items: list[dict[str, Any]] = []

    for _, row in readings_df.iterrows():
        reading_id = int(row["reading_id"]) if "reading_id" in readings_df.columns and pd.notna(row["reading_id"]) else None
        ts_val = row.get("timestamp")
        ts_str = ts_val.isoformat() if hasattr(ts_val, "isoformat") else str(ts_val)
        for sensor in SENSOR_COLUMNS:
            if sensor not in readings_df.columns or pd.isna(row[sensor]):
                continue
            val = float(row[sensor])
            spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
            entry = cfg.get(sensor, {}) if isinstance(cfg.get(sensor), dict) else {}
            warn_high = entry.get("warn_high", spec.warn_high)
            warn_low = entry.get("warn_low", spec.warn_low)
            unit = entry.get("unit", spec.unit)

            if warn_high is not None and float(warn_high) > 0 and val > float(warn_high):
                items.append(
                    {
                        "evidence_type": "sensor_threshold",
                        "reading_id": reading_id,
                        "anomaly_id": None,
                        "timestamp": ts_str,
                        "sensor": sensor,
                        "observed_value": round(val, 3),
                        "threshold": float(warn_high),
                        "direction": "above_warn_high",
                        "stance": "supporting",
                        "description": (
                            f"{sensor} reached {val:.2f} {unit} (> illustrative "
                            f"warn_high {float(warn_high):.2f} {unit}) at {ts_str}."
                        ),
                    }
                )
            elif warn_low is not None and float(warn_low) > 0 and val < float(warn_low):
                items.append(
                    {
                        "evidence_type": "sensor_threshold",
                        "reading_id": reading_id,
                        "anomaly_id": None,
                        "timestamp": ts_str,
                        "sensor": sensor,
                        "observed_value": round(val, 3),
                        "threshold": float(warn_low),
                        "direction": "below_warn_low",
                        "stance": "supporting",
                        "description": (
                            f"{sensor} dropped to {val:.2f} {unit} (< illustrative "
                            f"warn_low {float(warn_low):.2f} {unit}) at {ts_str}."
                        ),
                    }
                )
    return items


def extract_anomaly_evidence(
    anomalies: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert anomaly records into structured evidence items."""
    items: list[dict[str, Any]] = []
    for anom in anomalies:
        status = anom.get("review_status", "unreviewed")
        stance = "contradicting" if status == "false_positive" else "supporting"
        ts_val = anom.get("timestamp")
        ts_str = ts_val.isoformat() if hasattr(ts_val, "isoformat") else str(ts_val)
        score = float(anom.get("anomaly_score", 0.0))
        version = str(anom.get("detector_version", "unknown"))
        items.append(
            {
                "evidence_type": "anomaly",
                "reading_id": anom.get("reading_id"),
                "anomaly_id": anom.get("id"),
                "timestamp": ts_str,
                "anomaly_score": round(score, 4),
                "detector_version": version,
                "stance": stance,
                "description": (
                    f"Anomaly #{anom.get('id')} ({version}) score={score:.4f} "
                    f"[{status}] at {ts_str}."
                ),
            }
        )
    return items


def build_manual_evidence_payload(
    description: str,
    *,
    evidence_type: str = "manual_note",
    stance: str = "context",
    created_by: str = "investigator",
    reading_id: int | None = None,
    anomaly_id: int | None = None,
) -> dict[str, Any]:
    """Validate and construct a structured manual evidence item."""
    if evidence_type not in VALID_EVIDENCE_TYPES:
        raise ValueError(f"Unsupported evidence_type: '{evidence_type}'")
    if stance not in VALID_EVIDENCE_STANCES:
        raise ValueError(f"Unsupported stance: '{stance}'")
    if not description or not description.strip():
        raise ValueError("Evidence description cannot be empty.")
    return {
        "evidence_type": evidence_type,
        "stance": stance,
        "description": description.strip(),
        "reading_id": reading_id,
        "anomaly_id": anomaly_id,
        "created_by": created_by.strip() if created_by and created_by.strip() else "investigator",
    }
