"""Transparent deterministic rule-based root-cause hypothesis scorer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import ILLUSTRATIVE_SENSOR_RANGES

HYPOTHESIS_STATUS_LABEL = "Possible hypothesis — needs engineer review"
HYPOTHESIS_DISCLAIMER = (
    "Deterministic rule scores summarize observed sensor patterns, anomalies, and "
    "data-quality gaps. They suggest possible hypotheses for engineer review and "
    "never prove physical root cause."
)


def _sensor_bounds(
    sensor: str, sensor_config: dict[str, Any] | None
) -> tuple[float | None, float | None, str]:
    """Return (warn_low, warn_high, unit) from machine config or illustrative defaults."""
    spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
    cfg = sensor_config or {}
    entry = cfg.get(sensor, {}) if isinstance(cfg.get(sensor), dict) else {}
    return (
        entry.get("warn_low", spec.warn_low),
        entry.get("warn_high", spec.warn_high),
        str(entry.get("unit", spec.unit)),
    )


def _max_consecutive_true(mask: pd.Series) -> int:
    """Return longest run of consecutive True values."""
    best = 0
    curr = 0
    for val in mask.fillna(False).tolist():
        if bool(val):
            curr += 1
            best = max(best, curr)
        else:
            curr = 0
    return best


def _first_true_ts(df: pd.DataFrame, mask: pd.Series) -> pd.Timestamp | None:
    """Return earliest timestamp where mask is True, or None."""
    hits = df.loc[mask.fillna(False), "timestamp"]
    if hits.empty:
        return None
    return hits.iloc[0]


def _confidence_band(score: float) -> str:
    """Map numeric 0-100 score to an honest qualitative band."""
    if score >= 70.0:
        return "Moderate-High (Possible Hypothesis — Needs Engineer Review)"
    if score >= 40.0:
        return "Moderate (Possible Hypothesis — Needs Engineer Review)"
    return "Low (Weak / Incomplete Evidence — Needs Engineer Review)"


def _score_candidate(
    *,
    hypothesis_id: str,
    title: str,
    primary_sensor: str,
    secondary_sensor: str | None,
    expected_fault_class: str,
    ordered_df: pd.DataFrame,
    sensor_config: dict[str, Any] | None,
    anomalies: list[dict[str, Any]],
    attached_evidence: list[dict[str, Any]],
    data_quality: dict[str, Any],
    classifier_predictions: list[dict[str, Any]] | None,
    volatility_mode: bool = False,
) -> dict[str, Any]:
    """Evaluate one deterministic candidate hypothesis with full traceability."""
    supporting: list[str] = []
    contradicting: list[str] = []
    missing: list[str] = []
    rule_breakdown: list[dict[str, Any]] = []
    raw_score = 0.0
    contradiction_penalty = 0.0

    n_rows = len(ordered_df)
    if n_rows == 0:
        missing.append("No sensor readings inside incident window.")

    # 1. Primary sensor threshold exceedance & trend / volatility
    has_primary = (
        primary_sensor in ordered_df.columns
        and ordered_df[primary_sensor].notna().any()
    )
    primary_exceed_ts: pd.Timestamp | None = None
    if not has_primary:
        missing.append(f"Primary sensor '{primary_sensor}' has no readings.")
    else:
        series = pd.to_numeric(ordered_df[primary_sensor], errors="coerce")
        w_low, w_high, unit = _sensor_bounds(primary_sensor, sensor_config)
        exceed_mask = pd.Series(False, index=ordered_df.index)
        if w_high is not None and float(w_high) > 0:
            exceed_mask = exceed_mask | (series > float(w_high))
        if w_low is not None and float(w_low) > 0:
            exceed_mask = exceed_mask | (series < float(w_low))

        max_run = _max_consecutive_true(exceed_mask)
        primary_exceed_ts = _first_true_ts(ordered_df, exceed_mask)
        if max_run >= 2:
            pts = min(35.0, 20.0 + 3.0 * min(max_run, 5))
            raw_score += pts
            peak = float(series.max())
            trough = float(series.min())
            msg = (
                f"{primary_sensor} exceeded illustrative bounds for {max_run} "
                f"consecutive readings (min={trough:.2f}, max={peak:.2f} {unit})."
            )
            supporting.append(msg)
            rule_breakdown.append(
                {
                    "rule_id": f"{hypothesis_id}_THRESHOLD",
                    "description": msg,
                    "observed_value": f"max={peak:.2f}, min={trough:.2f} {unit}",
                    "threshold": f"[{w_low}, {w_high}] {unit}",
                    "points": round(pts, 1),
                    "evidence_ids": [],
                }
            )
        else:
            c_msg = (
                f"{primary_sensor} did not sustain threshold exceedance "
                f"(max consecutive={max_run})."
            )
            contradicting.append(c_msg)
            contradiction_penalty += 15.0

        # Trend / change-point or volatility check (first third vs last third)
        valid_vals = series.dropna()
        if len(valid_vals) >= 6:
            third = max(2, len(valid_vals) // 3)
            early = valid_vals.iloc[:third]
            late = valid_vals.iloc[-third:]
            if volatility_mode:
                early_std = float(early.std(ddof=0))
                late_std = float(late.std(ddof=0))
                if late_std > max(5.0, early_std * 2.0):
                    pts = 20.0
                    raw_score += pts
                    t_msg = (
                        f"{primary_sensor} variability increased sharply "
                        f"(std {early_std:.2f} -> {late_std:.2f} {unit})."
                    )
                    supporting.append(t_msg)
                    rule_breakdown.append(
                        {
                            "rule_id": f"{hypothesis_id}_VOLATILITY",
                            "description": t_msg,
                            "observed_value": f"late_std={late_std:.2f} {unit}",
                            "threshold": "> 2x baseline std & > 5.0",
                            "points": pts,
                            "evidence_ids": [],
                        }
                    )
            else:
                delta = float(late.mean() - early.mean())
                early_std = max(0.5, float(early.std(ddof=0)))
                if delta > 2.0 * early_std:
                    pts = 20.0
                    raw_score += pts
                    t_msg = (
                        f"{primary_sensor} trended upward (+{delta:.2f} {unit} "
                        "between early and late incident windows)."
                    )
                    supporting.append(t_msg)
                    rule_breakdown.append(
                        {
                            "rule_id": f"{hypothesis_id}_TREND",
                            "description": t_msg,
                            "observed_value": f"+{delta:.2f} {unit}",
                            "threshold": f"> {2.0 * early_std:.2f} {unit}",
                            "points": pts,
                            "evidence_ids": [],
                        }
                    )

    # 2. Corroborating secondary sensor & temporal order
    if secondary_sensor:
        has_sec = (
            secondary_sensor in ordered_df.columns
            and ordered_df[secondary_sensor].notna().any()
        )
        if not has_sec:
            missing.append(f"Corroborating sensor '{secondary_sensor}' unavailable.")
        elif has_primary:
            sec_s = pd.to_numeric(ordered_df[secondary_sensor], errors="coerce")
            sw_low, sw_high, s_unit = _sensor_bounds(secondary_sensor, sensor_config)
            sec_mask = pd.Series(False, index=ordered_df.index)
            if sw_high is not None and float(sw_high) > 0:
                sec_mask = sec_mask | (sec_s > float(sw_high))
            if sw_low is not None and float(sw_low) > 0:
                sec_mask = sec_mask | (sec_s < float(sw_low))
            sec_ts = _first_true_ts(ordered_df, sec_mask)
            if sec_mask.any():
                pts = 10.0
                raw_score += pts
                s_msg = f"Secondary sensor {secondary_sensor} also deviated ({s_unit})."
                supporting.append(s_msg)
                rule_breakdown.append(
                    {
                        "rule_id": f"{hypothesis_id}_SECONDARY",
                        "description": s_msg,
                        "observed_value": f"{int(sec_mask.sum())} readings out of bounds",
                        "threshold": f"[{sw_low}, {sw_high}] {s_unit}",
                        "points": pts,
                        "evidence_ids": [],
                    }
                )
            if (
                primary_exceed_ts is not None
                and sec_ts is not None
                and primary_exceed_ts <= sec_ts
            ):
                pts = 10.0
                raw_score += pts
                o_msg = (
                    f"Temporal precedence: {primary_sensor} deviated at "
                    f"{primary_exceed_ts.isoformat()} before/with {secondary_sensor}."
                )
                supporting.append(o_msg)
                rule_breakdown.append(
                    {
                        "rule_id": f"{hypothesis_id}_TEMPORAL_ORDER",
                        "description": o_msg,
                        "observed_value": primary_exceed_ts.isoformat(),
                        "threshold": f"<= {sec_ts.isoformat()}",
                        "points": pts,
                        "evidence_ids": [],
                    }
                )

    # 3. Anomaly detector corroboration & false-positive contradiction
    confirmed_or_unreviewed = [
        a for a in anomalies if a.get("review_status") != "false_positive"
    ]
    false_positives = [
        a for a in anomalies if a.get("review_status") == "false_positive"
    ]
    if confirmed_or_unreviewed:
        pts = 15.0
        raw_score += pts
        a_ids = [a.get("id") for a in confirmed_or_unreviewed[:10]]
        a_msg = f"{len(confirmed_or_unreviewed)} Isolation Forest anomalies flagged in window."
        supporting.append(a_msg)
        rule_breakdown.append(
            {
                "rule_id": f"{hypothesis_id}_ANOMALIES",
                "description": a_msg,
                "observed_value": f"{len(confirmed_or_unreviewed)} anomalies",
                "threshold": ">= 1 anomaly",
                "points": pts,
                "evidence_ids": a_ids,
            }
        )
    else:
        missing.append("No Isolation Forest anomalies recorded in incident window.")

    if false_positives and not confirmed_or_unreviewed:
        contradicting.append(
            f"All {len(false_positives)} flagged anomalies were marked false_positive."
        )
        contradiction_penalty += 15.0

    # 4. Classifier prediction corroboration (optional)
    if classifier_predictions:
        matched_cls = [
            p
            for p in classifier_predictions
            if p.get("gated_prediction") == expected_fault_class
        ]
        if matched_cls:
            pts = 10.0
            raw_score += pts
            c_msg = (
                f"Random Forest predicted '{expected_fault_class}' on "
                f"{len(matched_cls)} confident window rows."
            )
            supporting.append(c_msg)
            rule_breakdown.append(
                {
                    "rule_id": f"{hypothesis_id}_CLASSIFIER",
                    "description": c_msg,
                    "observed_value": f"{len(matched_cls)} rows",
                    "threshold": ">= 0.60 confidence",
                    "points": pts,
                    "evidence_ids": [],
                }
            )

    # 5. Human-attached contradicting / missing evidence
    for ev in attached_evidence:
        stance = ev.get("stance")
        desc = str(ev.get("description", ""))
        if stance == "contradicting":
            contradicting.append(f"Attached contradicting note (#{ev.get('id')}): {desc}")
            contradiction_penalty += 15.0
        elif stance == "missing":
            missing.append(f"Attached missing-evidence note (#{ev.get('id')}): {desc}")

    # 6. Data-quality confidence penalty
    dq_penalty = 0.0
    miss_pct = float(data_quality.get("missingness_pct", 0.0) or 0.0)
    gap_cnt = int(data_quality.get("time_gap_count", 0) or 0)
    flat_cnt = int(data_quality.get("flatline_count", 0) or 0)
    if miss_pct > 5.0:
        dq_penalty += min(20.0, round(miss_pct * 0.4, 1))
        missing.append(f"Window missingness is {miss_pct:.1f}% (reduces confidence).")
    if gap_cnt > 0:
        dq_penalty += min(15.0, gap_cnt * 5.0)
        missing.append(f"{gap_cnt} telemetry time gap(s) detected in window.")
    if flat_cnt > 0:
        dq_penalty += min(10.0, flat_cnt * 5.0)
        missing.append(f"{flat_cnt} sensor flatline interval(s) detected in window.")
    if len(missing) > 0 and miss_pct == 0 and gap_cnt == 0 and flat_cnt == 0:
        dq_penalty += min(10.0, 4.0 * len(missing))

    final_score = float(np.clip(raw_score - contradiction_penalty - dq_penalty, 0.0, 100.0))

    return {
        "hypothesis_id": hypothesis_id,
        "title": title,
        "status_label": HYPOTHESIS_STATUS_LABEL,
        "score": round(final_score, 1),
        "raw_score": round(raw_score, 1),
        "contradiction_penalty": round(contradiction_penalty, 1),
        "data_quality_penalty": round(dq_penalty, 1),
        "confidence_band": _confidence_band(final_score),
        "supporting_evidence": supporting,
        "contradicting_evidence": contradicting,
        "missing_evidence": missing,
        "rule_breakdown": rule_breakdown,
    }


def score_root_cause_hypotheses(
    readings_df: pd.DataFrame,
    *,
    sensor_config: dict[str, Any] | None = None,
    anomalies: list[dict[str, Any]] | None = None,
    attached_evidence: list[dict[str, Any]] | None = None,
    data_quality: dict[str, Any] | None = None,
    classifier_predictions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score and rank candidate root-cause hypotheses for an incident window."""
    if not readings_df.empty and "timestamp" in readings_df.columns:
        ordered = readings_df.copy()
        ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True)
        ordered = ordered.sort_values("timestamp").reset_index(drop=True)
    else:
        ordered = pd.DataFrame()

    anoms = anomalies or []
    ev_list = attached_evidence or []
    dq = data_quality or {}

    candidates = [
        _score_candidate(
            hypothesis_id="H1_OVERHEATING",
            title="Thermal buildup / cooling degradation",
            primary_sensor="temperature",
            secondary_sensor="current",
            expected_fault_class="overheating",
            ordered_df=ordered,
            sensor_config=sensor_config,
            anomalies=anoms,
            attached_evidence=ev_list,
            data_quality=dq,
            classifier_predictions=classifier_predictions,
            volatility_mode=False,
        ),
        _score_candidate(
            hypothesis_id="H2_ABNORMAL_VIBRATION",
            title="Bearing wear / mechanical imbalance",
            primary_sensor="vibration",
            secondary_sensor="rpm",
            expected_fault_class="abnormal_vibration",
            ordered_df=ordered,
            sensor_config=sensor_config,
            anomalies=anoms,
            attached_evidence=ev_list,
            data_quality=dq,
            classifier_predictions=classifier_predictions,
            volatility_mode=False,
        ),
        _score_candidate(
            hypothesis_id="H3_VOLTAGE_INSTABILITY",
            title="Electrical supply / voltage instability",
            primary_sensor="voltage",
            secondary_sensor="current",
            expected_fault_class="voltage_instability",
            ordered_df=ordered,
            sensor_config=sensor_config,
            anomalies=anoms,
            attached_evidence=ev_list,
            data_quality=dq,
            classifier_predictions=classifier_predictions,
            volatility_mode=True,
        ),
        _score_candidate(
            hypothesis_id="H4_LOAD_SURGE",
            title="Sustained mechanical over-load / current surge",
            primary_sensor="load",
            secondary_sensor="current",
            expected_fault_class="overheating",
            ordered_df=ordered,
            sensor_config=sensor_config,
            anomalies=anoms,
            attached_evidence=ev_list,
            data_quality=dq,
            classifier_predictions=classifier_predictions,
            volatility_mode=False,
        ),
    ]
    ranked = sorted(candidates, key=lambda h: h["score"], reverse=True)
    return {
        "hypotheses": ranked,
        "disclaimer": HYPOTHESIS_DISCLAIMER,
    }
