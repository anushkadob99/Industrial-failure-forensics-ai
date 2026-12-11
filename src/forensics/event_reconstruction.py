"""Chronological failure event reconstruction timeline with gaps and manual edits."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS

TIMELINE_STAGES: tuple[str, ...] = (
    "baseline",
    "first_deviation",
    "escalation",
    "alarm_anomaly",
    "stoppage_incident",
    "recovery_maintenance",
    "data_gap",
    "manual_observation",
)


def _to_utc_ts(val: Any) -> datetime:
    """Convert string/Timestamp/datetime into timezone-aware UTC datetime."""
    ts = pd.Timestamp(val)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.to_pydatetime()


def encode_manual_event(
    *,
    event_time: datetime,
    stage: str,
    description: str,
    edited_by: str,
    audit_log: list[dict[str, str]] | None = None,
) -> str:
    """Serialize a manual timeline observation with explicit audit history."""
    history = list(audit_log or [])
    history.append(
        {
            "edited_by": edited_by.strip() or "investigator",
            "edited_at": datetime.now(UTC).isoformat(),
            "note": description.strip(),
        }
    )
    payload = {
        "event_time": _to_utc_ts(event_time).isoformat(),
        "stage": stage,
        "description": description.strip(),
        "audit_log": history,
    }
    return json.dumps(payload)


def decode_manual_event(raw_description: str, fallback_ts: datetime) -> dict[str, Any]:
    """Decode stored manual timeline event JSON or fall back safely to plain text."""
    try:
        data = json.loads(raw_description)
        if isinstance(data, dict) and "event_time" in data:
            return {
                "event_time": _to_utc_ts(data["event_time"]),
                "stage": str(data.get("stage", "manual_observation")),
                "description": str(data.get("description", "")),
                "audit_log": list(data.get("audit_log", [])),
            }
    except (ValueError, TypeError):
        pass
    return {
        "event_time": _to_utc_ts(fallback_ts),
        "stage": "manual_observation",
        "description": raw_description,
        "audit_log": [],
    }


def reconstruct_event_timeline(
    readings_df: pd.DataFrame,
    *,
    sensor_config: dict[str, Any] | None = None,
    anomalies: list[dict[str, Any]] | None = None,
    maintenance_records: list[dict[str, Any]] | None = None,
    manual_events: list[dict[str, Any]] | None = None,
    data_quality: dict[str, Any] | None = None,
    incident_start: datetime | None = None,
    incident_end: datetime | None = None,
) -> dict[str, Any]:
    """Reconstruct chronological incident timeline with explicit data gaps."""
    events: list[dict[str, Any]] = []
    cfg = sensor_config or {}

    if not readings_df.empty and "timestamp" in readings_df.columns:
        ordered = readings_df.copy()
        ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True)
        ordered = ordered.sort_values("timestamp").reset_index(drop=True)

        # 1. Baseline reference from earliest quartile
        q1_end = max(3, len(ordered) // 4)
        baseline_slice = ordered.iloc[:q1_end]
        base_ts = baseline_slice["timestamp"].iloc[0].to_pydatetime()
        present_sensors = [
            s for s in SENSOR_COLUMNS if s in ordered.columns and ordered[s].notna().any()
        ]
        summary_parts = [
            f"{s}={baseline_slice[s].median():.2f}"
            for s in present_sensors[:4]
            if pd.notna(baseline_slice[s].median())
        ]
        events.append(
            {
                "timestamp": base_ts,
                "stage": "baseline",
                "source": "telemetry",
                "title": "Baseline Window Start",
                "details": "Median baseline: " + (", ".join(summary_parts) or "N/A"),
                "is_uncertain": False,
                "audit_info": "automated",
            }
        )

        # 2. First sustained deviation (> 2.5*baseline std or outside warn bounds)
        first_dev_ts: datetime | None = None
        first_dev_detail = ""
        first_esc_ts: datetime | None = None
        first_esc_detail = ""

        for s in present_sensors:
            series = pd.to_numeric(ordered[s], errors="coerce")
            base_vals = pd.to_numeric(baseline_slice[s], errors="coerce").dropna()
            if base_vals.empty:
                continue
            b_med = float(base_vals.median())
            b_std = max(0.5, float(base_vals.std(ddof=0)))
            spec = ILLUSTRATIVE_SENSOR_RANGES[s]
            entry = cfg.get(s, {}) if isinstance(cfg.get(s), dict) else {}
            w_high = entry.get("warn_high", spec.warn_high)
            w_low = entry.get("warn_low", spec.warn_low)
            unit = entry.get("unit", spec.unit)

            dev_mask = (series - b_med).abs() > 3.0 * b_std
            if dev_mask.any():
                idx = int(dev_mask.idxmax())
                cand_ts = ordered["timestamp"].iloc[idx].to_pydatetime()
                if first_dev_ts is None or cand_ts < first_dev_ts:
                    first_dev_ts = cand_ts
                    first_dev_detail = (
                        f"First notable shift in {s}: {float(series.iloc[idx]):.2f} {unit} "
                        f"(baseline median {b_med:.2f} {unit})."
                    )

            thresh_mask = pd.Series(False, index=ordered.index)
            if w_high is not None and float(w_high) > 0:
                thresh_mask = thresh_mask | (series > float(w_high))
            if w_low is not None and float(w_low) > 0:
                thresh_mask = thresh_mask | (series < float(w_low))
            # Sustained escalation: two consecutive threshold crossings
            sustained = thresh_mask & thresh_mask.shift(1, fill_value=False)
            if sustained.any():
                idx = int(sustained.idxmax())
                cand_ts = ordered["timestamp"].iloc[idx].to_pydatetime()
                if first_esc_ts is None or cand_ts < first_esc_ts:
                    first_esc_ts = cand_ts
                    first_esc_detail = (
                        f"Sustained threshold escalation on {s}: "
                        f"{float(series.iloc[idx]):.2f} {unit}."
                    )

        if first_dev_ts is not None:
            events.append(
                {
                    "timestamp": first_dev_ts,
                    "stage": "first_deviation",
                    "source": "telemetry",
                    "title": "First Sensor Deviation",
                    "details": first_dev_detail,
                    "is_uncertain": False,
                    "audit_info": "automated",
                }
            )
        if first_esc_ts is not None:
            events.append(
                {
                    "timestamp": first_esc_ts,
                    "stage": "escalation",
                    "source": "telemetry",
                    "title": "Threshold Escalation",
                    "details": first_esc_detail,
                    "is_uncertain": False,
                    "audit_info": "automated",
                }
            )

    # 3. Anomaly alerts
    for anom in anomalies or []:
        if anom.get("review_status") == "false_positive":
            continue
        events.append(
            {
                "timestamp": _to_utc_ts(anom["timestamp"]),
                "stage": "alarm_anomaly",
                "source": "isolation_forest",
                "title": f"Anomaly #{anom.get('id')} Flagged",
                "details": (
                    f"Score={float(anom.get('anomaly_score', 0.0)):.4f} "
                    f"({anom.get('detector_version', 'iforest')}, "
                    f"status={anom.get('review_status', 'unreviewed')})"
                ),
                "is_uncertain": anom.get("review_status") == "unreviewed",
                "audit_info": "automated",
            }
        )

    # 4. Stoppage / incident end marker
    if incident_end is not None:
        events.append(
            {
                "timestamp": _to_utc_ts(incident_end),
                "stage": "stoppage_incident",
                "source": "case_window",
                "title": "Recorded Incident Window End / Stoppage",
                "details": "Case incident_end boundary (verify exact stoppage log if unconfirmed).",
                "is_uncertain": True,
                "audit_info": "case_record",
            }
        )
    elif incident_start is not None:
        events.append(
            {
                "timestamp": _to_utc_ts(incident_start),
                "stage": "stoppage_incident",
                "source": "case_window",
                "title": "Recorded Incident Start",
                "details": "Case incident_start boundary.",
                "is_uncertain": True,
                "audit_info": "case_record",
            }
        )

    # 5. Maintenance & recovery actions
    for maint in maintenance_records or []:
        events.append(
            {
                "timestamp": _to_utc_ts(maint["event_date"]),
                "stage": "recovery_maintenance",
                "source": "maintenance",
                "title": f"Maintenance: {maint['action']}",
                "details": (
                    f"Downtime: {maint.get('downtime_minutes', 0)} min. "
                    f"{maint.get('notes') or ''}"
                ).strip(),
                "is_uncertain": False,
                "audit_info": "maintenance_record",
            }
        )

    # 6. Missing telemetry gaps (explicitly flagged!)
    for gap in (data_quality or {}).get("time_gaps", []):
        events.append(
            {
                "timestamp": _to_utc_ts(gap["start"]),
                "stage": "data_gap",
                "source": "data_quality",
                "title": f"Missing Telemetry Gap ({gap['duration_seconds']}s)",
                "details": f"No readings recorded from {gap['start']} to {gap['end']}.",
                "is_uncertain": True,
                "audit_info": "data_quality",
            }
        )

    # 7. Audited manual investigator observations
    for m_ev in manual_events or []:
        decoded = decode_manual_event(
            str(m_ev["description"]), fallback_ts=m_ev["created_at"]
        )
        audit_entries = decoded.get("audit_log", [])
        last_editor = (
            audit_entries[-1]["edited_by"]
            if audit_entries
            else m_ev.get("created_by", "investigator")
        )
        last_when = (
            audit_entries[-1]["edited_at"]
            if audit_entries
            else _to_utc_ts(m_ev["created_at"]).isoformat()
        )
        events.append(
            {
                "timestamp": decoded["event_time"],
                "stage": decoded["stage"],
                "source": f"manual (#{m_ev['id']})",
                "title": f"Investigator Note ({decoded['stage']})",
                "details": decoded["description"],
                "is_uncertain": False,
                "audit_info": f"by {last_editor} at {last_when}",
                "evidence_id": m_ev["id"],
                "audit_log": audit_entries,
            }
        )

    ordered_events = sorted(events, key=lambda e: e["timestamp"])
    return {
        "events": ordered_events,
        "gap_count": len((data_quality or {}).get("time_gaps", [])),
        "uncertain_count": sum(1 for e in ordered_events if e["is_uncertain"]),
    }
