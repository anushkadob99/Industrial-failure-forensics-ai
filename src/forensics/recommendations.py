"""Rule-based corrective action recommendation engine with strict safety guardrails."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS

VALID_PRIORITY_LEVELS: tuple[str, ...] = ("High", "Medium", "Low")
VALID_CONFIRMATION_STATUSES: tuple[str, ...] = (
    "pending_review",
    "technician_confirmed",
    "modified",
    "dismissed_false_positive",
)

LOTO_SAFETY_NOTICE = (
    "SAFETY NOTICE: Recommendations are advisory decision-support only — never perform "
    "physical inspection or maintenance on energized, pressurized, or rotating equipment. "
    "Follow certified Lockout/Tagout (LOTO), zero-energy verification, and site permit-to-work "
    "procedures using qualified maintenance personnel."
)

ELECTRICAL_SAFETY_NOTICE = (
    "ELECTRICAL SAFETY WARNING: Never open panels or test terminals on energized equipment. "
    "Escalate abnormal current, phase imbalance, or voltage instability to qualified electrical "
    "personnel under verified de-energization and Lockout/Tagout (LOTO) controls."
)

EVIDENCE_DISCLAIMER = (
    "Observed sensor evidence describes measured telemetry patterns; listed causes are "
    "unverified engineering possibilities until confirmed by qualified technician inspection."
)


def _sensor_bounds(
    sensor: str, sensor_config: dict[str, Any] | None
) -> tuple[float | None, float | None, str]:
    """Return configured or illustrative warning bounds and unit for a sensor."""
    spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
    cfg = sensor_config if isinstance(sensor_config, dict) else {}
    entry = cfg.get(sensor, {}) if isinstance(cfg.get(sensor), dict) else {}
    w_low = entry.get("warn_low", spec.warn_low)
    w_high = entry.get("warn_high", spec.warn_high)
    unit = str(entry.get("unit") or spec.unit)
    return (
        float(w_low) if w_low is not None else None,
        float(w_high) if w_high is not None else None,
        unit,
    )


def _evidence_strength_band(score: float, dq_penalty: float = 0.0) -> tuple[str, float]:
    """Map evidence score (0-100) cleanly to qualitative strength after data-quality penalty."""
    adjusted = float(np.clip(score - dq_penalty, 0.0, 100.0))
    if adjusted >= 70.0:
        return "Strong", round(adjusted, 1)
    if adjusted >= 40.0:
        return "Moderate", round(adjusted, 1)
    return "Weak", round(adjusted, 1)


def _priority_from_evidence(
    *,
    evidence_score: float,
    breach_count: int,
    confirmed_anomaly_count: int,
    has_recent_breach: bool,
) -> str:
    """Determine advisory priority conservatively from grounded severity & confirmation."""
    if confirmed_anomaly_count >= 1 or (evidence_score >= 70.0 and breach_count >= 3):
        return "High"
    if evidence_score >= 45.0 or (has_recent_breach and breach_count >= 1):
        return "Medium"
    return "Low"


_SENSOR_RULE_CATALOG: dict[str, dict[str, Any]] = {
    "vibration": {
        "rule_code": "REC_HIGH_VIBRATION",
        "symptom": "Elevated mechanical vibration above threshold or baseline norm",
        "possible_causes": [
            "Progressive rolling-element bearing wear or surface spalling",
            "Shaft or coupling misalignment following thermal growth or reassembly",
            "Rotor/impeller unbalance or buildup of process debris",
            "Structural mounting/foundation bolt looseness or resonance",
        ],
        "inspection_steps": [
            "Review multi-hour vibration amplitude and RMS trend progression relative to RPM and load.",
            "After equipment shutdown and Lockout/Tagout (LOTO), check coupling alignment and mounting bolt torque.",
            "Schedule non-intrusive portable vibration spectrum / bearing condition check with a reliability specialist.",
            "Verify bearing housing seals and lubrication cleanliness during safe dead-machine inspection.",
        ],
        "suggested_action": (
            "Schedule qualified mechanical inspection covering bearing condition, shaft alignment, "
            "and mounting tightness under Lockout/Tagout (LOTO)."
        ),
        "safety_notice": LOTO_SAFETY_NOTICE,
    },
    "temperature": {
        "rule_code": "REC_HIGH_TEMPERATURE",
        "symptom": "Elevated operating temperature indicating sustained thermal buildup",
        "possible_causes": [
            "Cooling system degradation (blocked strainer, fouled heat exchanger, or reduced fan airflow)",
            "Inadequate, contaminated, or degraded bearing/gear lubrication",
            "Sustained mechanical overload or excessive friction at rotating interfaces",
            "Elevated ambient inlet temperature reducing thermal dissipation margin",
        ],
        "inspection_steps": [
            "Correlate temperature ramp rate against load %, motor current, and ambient/coolant conditions.",
            "Inspect cooling airflow paths, vents, coolant valve position, and flow indicators safely from outside guards.",
            "Schedule safe zero-energy inspection of oil sight-glass level, lubrication quality, and heat-exchanger fouling.",
        ],
        "suggested_action": (
            "Arrange qualified mechanical/cooling inspection covering heat removal, lubrication health, "
            "and operating load under verified shutdown/LOTO."
        ),
        "safety_notice": LOTO_SAFETY_NOTICE,
    },
    "current": {
        "rule_code": "REC_ABNORMAL_CURRENT",
        "symptom": "Abnormal motor current draw exceeding nominal warning range",
        "possible_causes": [
            "Sustained mechanical overload or downstream process resistance increasing shaft torque",
            "High-resistance, loose, or corroded electrical termination causing imbalance",
            "Supply voltage sag forcing higher current draw at constant shaft power",
            "Early motor winding or insulation stress (requires qualified off-line electrical testing)",
        ],
        "inspection_steps": [
            "Cross-check current draw alongside load %, voltage stability, and RPM timestamps.",
            "Request qualified electrical technician infrared thermography from safe arc-flash distance while closed.",
            "Under certified de-energization and LOTO, inspect terminal lugs, contactor condition, and insulation resistance.",
        ],
        "suggested_action": (
            "Escalate to qualified electrical and mechanical engineers for de-energized terminal check "
            "and motor-load verification (do not service energized circuits)."
        ),
        "safety_notice": ELECTRICAL_SAFETY_NOTICE,
    },
    "voltage": {
        "rule_code": "REC_ABNORMAL_VOLTAGE",
        "symptom": "Supply voltage excursion or excessive voltage volatility",
        "possible_causes": [
            "Upstream utility feeder sags/swells or heavy adjacent inductive switching",
            "Loose switchgear busbar, breaker stab, or transformer tap instability",
            "Power-factor correction capacitor switching transient or phase imbalance",
        ],
        "inspection_steps": [
            "Review voltage min/max spread and standard deviation relative to motor current and RPM dips.",
            "Inspect upstream distribution power-quality logs and VFD DC-bus event history without opening live covers.",
            "Under electrical permit-to-work and LOTO, have qualified electricians check feeder connections and protection settings.",
        ],
        "suggested_action": (
            "Request facility electrical engineering audit of upstream power quality and "
            "de-energized feeder connection inspection."
        ),
        "safety_notice": ELECTRICAL_SAFETY_NOTICE,
    },
    "rpm": {
        "rule_code": "REC_ABNORMAL_RPM",
        "symptom": "Rotational speed outside nominal window or speed instability",
        "possible_causes": [
            "Variable-frequency drive (VFD) speed reference hunting, ramp limit, or fault derating",
            "Mechanical drive belt/coupling slippage under changing load torque",
            "Heavy process load step or incipient mechanical binding dragging rotor speed down",
        ],
        "inspection_steps": [
            "Compare RPM deviations against load %, current spikes, and voltage disturbances over the same window.",
            "Inspect non-intrusive VFD/PLC speed-control diagnostics and fault history logs.",
            "During verified shutdown and LOTO, inspect belts, sheaves, keyways, and couplings for wear or slip.",
        ],
        "suggested_action": (
            "Schedule drive-system parameter review and zero-energy mechanical transmission inspection."
        ),
        "safety_notice": LOTO_SAFETY_NOTICE,
    },
    "load": {
        "rule_code": "REC_SUSTAINED_HIGH_LOAD",
        "symptom": "Sustained mechanical/process load exceeding upper warning limit",
        "possible_causes": [
            "Process over-feeding, downstream choke, or material buildup increasing resistance",
            "Operating setpoint scheduled above design rated continuous duty",
            "Mechanical drag or binding downstream consuming extra shaft torque",
        ],
        "inspection_steps": [
            "Verify production feed rates, valve/damper positions, and process setpoints against design limits.",
            "Check concurrent temperature and motor current elevation to assess thermal overload risk.",
            "Under LOTO shutdown, inspect downstream conveyor/impeller/gearbox components for obstruction or binding.",
        ],
        "suggested_action": (
            "Review operating throughput setpoints and schedule safe shutdown inspection for downstream binding."
        ),
        "safety_notice": LOTO_SAFETY_NOTICE,
    },
}


def generate_recommendations_from_telemetry(
    *,
    machine_id: str,
    readings_df: pd.DataFrame,
    sensor_config: dict[str, Any] | None = None,
    anomalies: list[dict[str, Any]] | None = None,
    attached_evidence: list[dict[str, Any]] | None = None,
    data_quality: dict[str, Any] | None = None,
    investigation_id: int | None = None,
    now_ts: datetime | None = None,
) -> list[dict[str, Any]]:
    """Generate evidence-grounded advisory corrective recommendations from observed data.

    Returns an empty list for healthy machines with zero threshold/drift/anomaly signals
    rather than fabricating unnecessary maintenance tasks.
    """
    generated_at = now_ts or datetime.now(UTC)
    if readings_df.empty:
        return []

    ordered = readings_df.copy()
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True, errors="coerce")
    ordered = ordered.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if ordered.empty:
        return []

    anoms = anomalies or []
    active_anoms = [a for a in anoms if a.get("review_status") != "false_positive"]
    confirmed_anoms = [a for a in active_anoms if a.get("review_status") == "confirmed"]
    fp_only = bool(anoms) and not active_anoms

    dq = data_quality or {}
    miss_pct = float(dq.get("missingness_pct", 0.0) or 0.0)
    gap_cnt = int(dq.get("time_gap_count", 0) or 0)
    dq_penalty = min(25.0, (miss_pct * 0.4 if miss_pct > 5.0 else 0.0) + gap_cnt * 4.0)

    ev_items = attached_evidence or []
    supporting_notes = [
        f"Case evidence #{ev.get('id')}: {ev.get('description')}"
        for ev in ev_items
        if ev.get("stance") == "supporting" and ev.get("description")
    ][:3]

    recommendations: list[dict[str, Any]] = []
    triggered_sensors: set[str] = set()

    for sensor in SENSOR_COLUMNS:
        if sensor not in ordered.columns or not ordered[sensor].notna().any():
            continue

        series = pd.to_numeric(ordered[sensor], errors="coerce")
        valid = series.dropna()
        if valid.empty:
            continue

        w_low, w_high, unit = _sensor_bounds(sensor, sensor_config)
        high_mask = (series > w_high) if (w_high is not None and w_high > 0) else pd.Series(False, index=ordered.index)
        low_mask = (series < w_low) if (w_low is not None and w_low > 0) else pd.Series(False, index=ordered.index)
        breach_mask = high_mask | low_mask
        breach_count = int(breach_mask.sum())

        latest_val = float(valid.iloc[-1])
        peak_val = float(valid.max())
        min_val = float(valid.min())
        baseline_mean = float(valid.iloc[: max(3, len(valid) // 2)].mean())
        baseline_std = float(valid.iloc[: max(3, len(valid) // 2)].std(ddof=0))
        recent_tail_mean = float(valid.tail(min(3, len(valid))).mean())
        recent_tail_z = (
            ((recent_tail_mean - baseline_mean) / baseline_std)
            if baseline_std > 1e-6
            else 0.0
        )

        # Also check sharp trend shift when enough samples exist
        upward_shift = False
        volatility_jump = False
        if len(valid) >= 9:
            third = max(3, len(valid) // 3)
            early = valid.iloc[:third]
            late = valid.iloc[-third:]
            if sensor in {"voltage", "rpm"}:
                early_s = max(0.5, float(early.std(ddof=0)))
                if float(late.std(ddof=0)) > max(4.0, 2.2 * early_s):
                    volatility_jump = True
            else:
                shift = float(late.mean() - early.mean())
                if shift > max(1e-6, 2.5 * max(0.25, float(early.std(ddof=0)))):
                    upward_shift = True

        # Trigger sensor rule directionally so e.g. cooling below baseline never triggers High Temp
        high_only = sensor in {"temperature", "vibration", "current", "load"}
        sustained_drift = (
            recent_tail_z >= 2.8 if high_only else abs(recent_tail_z) >= 2.8
        )
        recent_breach = bool(breach_mask.tail(min(6, len(ordered))).any())
        triggered_by_anomaly_match = any(
            sensor in (a.get("contributing_sensors") or [])
            for a in active_anoms
        )
        if (
            breach_count == 0
            and not sustained_drift
            and not upward_shift
            and not volatility_jump
            and not triggered_by_anomaly_match
        ):
            continue

        triggered_sensors.add(sensor)
        rule_spec = _SENSOR_RULE_CATALOG[sensor]
        evidence_lines: list[str] = []
        raw_score = 0.0

        if breach_count > 0:
            raw_score += min(45.0, 22.0 + 4.5 * min(breach_count, 5))
            first_ts = ordered.loc[breach_mask, "timestamp"].iloc[0].strftime("%Y-%m-%d %H:%M UTC")
            last_ts = ordered.loc[breach_mask, "timestamp"].iloc[-1].strftime("%Y-%m-%d %H:%M UTC")
            bounds_str = f"[{w_low if w_low is not None else '-inf'}, {w_high if w_high is not None else '+inf'}] {unit}"
            evidence_lines.append(
                f"Observed {breach_count} out-of-bounds reading(s) for `{sensor}` "
                f"(latest={latest_val:.2f}, peak={peak_val:.2f}, min={min_val:.2f} {unit}; "
                f"configured warning band={bounds_str}; window {first_ts} to {last_ts})."
            )
        elif sustained_drift:
            raw_score += 28.0
            evidence_lines.append(
                f"Observed sustained `{sensor}` shift of {recent_tail_z:+.2f}σ (latest={latest_val:.2f}, "
                f"3-point mean={recent_tail_mean:.2f} vs baseline mean {baseline_mean:.2f} {unit})."
            )

        if upward_shift:
            raw_score += 18.0
            evidence_lines.append(
                f"Sustained upward shift detected in late window for `{sensor}` ({unit})."
            )
        if volatility_jump:
            raw_score += 18.0
            evidence_lines.append(
                f"Increased short-term signal volatility detected in late window for `{sensor}` ({unit})."
            )

        matched_anoms = [
            a for a in active_anoms
            if sensor in (a.get("contributing_sensors") or [])
            or (a.get("reviewer_notes") and sensor in str(a.get("reviewer_notes")).lower())
        ]
        if matched_anoms:
            raw_score += 20.0
            anom_ids = [f"#{a.get('id')}" for a in matched_anoms[:5] if a.get("id") is not None]
            confirmed_tag = (
                f" (includes {sum(1 for a in matched_anoms if a.get('review_status') == 'confirmed')} confirmed failure(s))"
                if any(a.get("review_status") == "confirmed" for a in matched_anoms)
                else " (statistical Isolation Forest predictions)"
            )
            evidence_lines.append(
                f"{len(matched_anoms)} flagged anomaly record(s) corroborate `{sensor}` shift "
                f"{', '.join(anom_ids)}{confirmed_tag}."
            )
        elif active_anoms:
            raw_score += 8.0
            evidence_lines.append(
                f"{len(active_anoms)} active fleet anomaly record(s) exist for machine `{machine_id}` in monitoring window."
            )

        if supporting_notes:
            evidence_lines.extend(supporting_notes)
        if fp_only:
            raw_score = max(0.0, raw_score - 20.0)
            evidence_lines.append(
                "Note: Existing ML anomalies on this machine were marked false_positive; verify sensor calibration."
            )
        if dq_penalty > 0:
            evidence_lines.append(
                f"Data-quality note: window missingness={miss_pct:.1f}%, time_gaps={gap_cnt} (confidence adjusted)."
            )

        strength, final_score = _evidence_strength_band(raw_score, dq_penalty)
        priority = _priority_from_evidence(
            evidence_score=final_score,
            breach_count=breach_count,
            confirmed_anomaly_count=sum(
                1 for a in matched_anoms if a.get("review_status") == "confirmed"
            ),
            has_recent_breach=recent_breach,
        )

        matched_anom_id = next(
            (a.get("id") for a in matched_anoms if a.get("id") is not None),
            next((a.get("id") for a in active_anoms if a.get("id") is not None), None),
        )
        recommendations.append(
            {
                "machine_id": machine_id,
                "investigation_id": investigation_id,
                "anomaly_id": matched_anom_id,
                "rule_code": rule_spec["rule_code"],
                "detected_symptom": rule_spec["symptom"],
                "possible_causes": list(rule_spec["possible_causes"]),
                "recommended_inspection_steps": list(rule_spec["inspection_steps"]),
                "suggested_action": rule_spec["suggested_action"],
                "priority": priority,
                "supporting_evidence": evidence_lines,
                "evidence_strength": strength,
                "evidence_score": final_score,
                "safety_notice": rule_spec["safety_notice"],
                "confirmation_status": "pending_review",
                "created_at": generated_at,
                "evidence_disclaimer": EVIDENCE_DISCLAIMER,
            }
        )

    # Multi-sensor statistical anomaly fallback if anomalies exist without single-sensor rule firing
    if not recommendations and active_anoms:
        anom_ids = [f"#{a.get('id')}" for a in active_anoms[:6] if a.get("id") is not None]
        first_anom_id = next(
            (a.get("id") for a in active_anoms if a.get("id") is not None), None
        )
        raw_score = 45.0 + (25.0 if confirmed_anoms else 0.0)
        strength, final_score = _evidence_strength_band(raw_score, dq_penalty)
        recommendations.append(
            {
                "machine_id": machine_id,
                "investigation_id": investigation_id,
                "anomaly_id": first_anom_id,
                "rule_code": "REC_MULTISENSOR_ANOMALY",
                "detected_symptom": "Multi-sensor statistical deviation flagged by Isolation Forest without a single-channel limit breach",
                "possible_causes": [
                    "Subtle multi-variable operating regime shift relative to earlier baseline history",
                    "Early incipient degradation occurring below static threshold limits",
                    "Sensor calibration drift, wiring noise, or benign workload change (unconfirmed)",
                ],
                "recommended_inspection_steps": [
                    "Review multi-sensor correlation and Isolation Forest anomaly score timestamps in Sensor Monitoring.",
                    "Check contributing channel z-scores and compare against production schedule or operator logs.",
                    "Confirm sensor mounting and signal integrity before dispatching intrusive maintenance.",
                ],
                "suggested_action": (
                    "Perform engineering triage to validate statistical anomaly vs normal regime change before repair dispatch."
                ),
                "priority": "High" if confirmed_anoms else "Medium",
                "supporting_evidence": [
                    f"{len(active_anoms)} active Isolation Forest anomaly record(s) ({', '.join(anom_ids)}) without single-sensor limit breach.",
                    *supporting_notes,
                ],
                "evidence_strength": strength,
                "evidence_score": final_score,
                "safety_notice": LOTO_SAFETY_NOTICE,
                "confirmation_status": "pending_review",
                "created_at": generated_at,
                "evidence_disclaimer": EVIDENCE_DISCLAIMER,
            }
        )

    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    recommendations.sort(
        key=lambda r: (priority_rank.get(r["priority"], 9), -r["evidence_score"])
    )
    return recommendations
