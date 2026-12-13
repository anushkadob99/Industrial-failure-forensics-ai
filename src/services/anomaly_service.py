"""Service orchestration for anomaly detection, persistence, and review."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from src.config import (
    CLASSIFIER_UNCERTAIN_THRESHOLD,
    DEFAULT_RANDOM_SEED,
    SENSOR_COLUMNS,
)
from src.data.synthetic_generator import SYNTHETIC_SOURCE_LABEL
from src.database import repository as repo
from src.database.connection import get_session, init_db
from src.database.models import SensorReading
from src.ml.anomaly_detector import (
    AnomalyDetectorError,
    run_chronological_isolation_forest,
)
from src.ml.evaluation import evaluate_fault_classification
from src.ml.fault_classifier import (
    FaultClassifierError,
    train_time_aware_fault_classifier,
)
from src.ml.model_registry import save_model_artifact
from src.services.monitoring_service import evaluate_reading_thresholds


class AnomalyServiceError(Exception):
    """Raised when anomaly detection or review persistence fails."""


VALID_REVIEW_STATUSES = ("unreviewed", "confirmed", "false_positive")


def _to_utc(dt: datetime | None) -> datetime | None:
    """Normalize optional datetime to timezone-aware UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def classify_anomaly_severity(
    anomaly_score: float | None,
    *,
    threshold_used: float | None = 0.0,
    exceedance_count: int = 0,
) -> str:
    """Deterministically tier Isolation Forest anomaly severity without inventing probability.

    More negative Isolation Forest decision scores indicate stronger isolation relative
    to baseline history; scores are combined strictly with explicit threshold exceedances.
    """
    thr = 0.0 if threshold_used is None or not math.isfinite(threshold_used) else float(threshold_used)
    if anomaly_score is None or not math.isfinite(anomaly_score):
        distance = 0.0
    else:
        distance = max(0.0, thr - float(anomaly_score))

    if distance >= 0.12 or (distance >= 0.05 and exceedance_count >= 2) or exceedance_count >= 3:
        return "high"
    if distance >= 0.05 or exceedance_count >= 1:
        return "moderate"
    return "low"


def _compute_baseline_sensor_stats(
    readings: list[SensorReading],
) -> dict[str, dict[str, float]]:
    """Compute finite sample mean and std per sensor from machine sensor readings."""
    stats: dict[str, dict[str, float]] = {}
    for sensor in SENSOR_COLUMNS:
        vals = [
            float(getattr(r, sensor))
            for r in readings
            if getattr(r, sensor) is not None and math.isfinite(float(getattr(r, sensor)))
        ]
        if len(vals) >= 2:
            arr = np.asarray(vals, dtype=float)
            stats[sensor] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=0)),
            }
    return stats


def explain_flagged_anomaly(
    *,
    anomaly_score: float | None,
    threshold_used: float | None = 0.0,
    reading_values: dict[str, Any] | None = None,
    sensor_config: dict[str, Any] | None = None,
    baseline_stats: dict[str, dict[str, float]] | None = None,
    reviewer_notes: str | None = None,
) -> dict[str, Any]:
    """Build deterministic severity tier and grounded sensor deviation explanation."""
    _, exceeded = evaluate_reading_thresholds(reading_values, sensor_config)
    severity = classify_anomaly_severity(
        anomaly_score,
        threshold_used=threshold_used,
        exceedance_count=len(exceeded),
    )

    baseline_deviations: list[dict[str, Any]] = []
    if isinstance(reading_values, dict) and baseline_stats:
        for sensor in SENSOR_COLUMNS:
            raw = reading_values.get(sensor)
            if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
                continue
            stat = baseline_stats.get(sensor)
            if not stat or stat["std"] <= 1e-9:
                continue
            val = float(raw)
            z_score = (val - stat["mean"]) / stat["std"]
            if abs(z_score) >= 1.5:
                baseline_deviations.append(
                    {
                        "sensor": sensor,
                        "value": round(val, 3),
                        "baseline_mean": round(stat["mean"], 3),
                        "z_score": round(z_score, 2),
                    }
                )
    baseline_deviations.sort(key=lambda item: abs(item["z_score"]), reverse=True)

    contributing_sensors: list[str] = []
    for item in exceeded:
        if item["sensor"] not in contributing_sensors:
            contributing_sensors.append(item["sensor"])
    for item in baseline_deviations:
        if item["sensor"] not in contributing_sensors:
            contributing_sensors.append(item["sensor"])

    parts: list[str] = []
    if exceeded:
        exceed_text = ", ".join(
            f"{e['sensor']}={e['value']} {e['unit']} ({e['bound']} {e['limit']})"
            for e in exceeded
        )
        parts.append(f"Threshold exceedance: {exceed_text}")
    if baseline_deviations:
        top_devs = baseline_deviations[:3]
        dev_text = ", ".join(
            f"{d['sensor']} {d['z_score']:+.2f}σ vs baseline mean ({d['baseline_mean']})"
            for d in top_devs
        )
        parts.append(f"Baseline shift: {dev_text}")

    score_text = f"{anomaly_score:.4f}" if anomaly_score is not None and math.isfinite(anomaly_score) else "N/A"
    thr_text = f"{threshold_used:.4f}" if threshold_used is not None and math.isfinite(threshold_used) else "0.0000"
    if not parts:
        if reading_values is None:
            parts.append(
                f"Linked reading unavailable; flagged by Isolation Forest score {score_text} (< {thr_text})."
            )
        else:
            parts.append(
                f"Multi-sensor statistical outlier (score {score_text} < {thr_text}); "
                "individual sensors remained within illustrative thresholds."
            )
    if reviewer_notes and reviewer_notes.strip():
        parts.append(f"Notes: {reviewer_notes.strip()}")

    return {
        "severity": severity,
        "contributing_sensors": contributing_sensors,
        "threshold_exceedances": exceeded,
        "baseline_deviations": baseline_deviations,
        "explanation": " | ".join(parts),
    }


def detect_machine_anomalies(
    machine_id: str,
    *,
    split_time: datetime | None = None,
    train_ratio: float = 0.5,
    contamination: float = 0.05,
    random_seed: int = DEFAULT_RANDOM_SEED,
    window: int = 6,
    score_threshold: float = 0.0,
    database_url: str | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Fit Isolation Forest on baseline window, score later readings, and persist."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            machine = repo.get_machine(session, machine_id)
            if machine is None:
                raise AnomalyServiceError(f"Machine '{machine_id}' not found.")
            readings = repo.list_sensor_readings(session, machine_id=machine_id)
            if not readings:
                raise AnomalyServiceError(
                    f"No sensor readings available for '{machine_id}'."
                )

            df = pd.DataFrame(
                [
                    {
                        "reading_id": r.id,
                        "machine_id": r.machine_id,
                        "timestamp": (
                            r.timestamp.replace(tzinfo=UTC)
                            if r.timestamp.tzinfo is None
                            else r.timestamp.astimezone(UTC)
                        ),
                        "temperature": r.temperature,
                        "vibration": r.vibration,
                        "voltage": r.voltage,
                        "current": r.current,
                        "rpm": r.rpm,
                        "load": r.load,
                        "failure_label": r.failure_label,
                    }
                    for r in readings
                ]
            )
            sensor_cfg = (
                machine.sensor_config_json
                if isinstance(machine.sensor_config_json, dict)
                else None
            )

        output = run_chronological_isolation_forest(
            df,
            split_time=split_time,
            train_ratio=train_ratio,
            contamination=contamination,
            random_seed=random_seed,
            window=window,
            score_threshold=score_threshold,
            sensor_config=sensor_cfg,
        )

        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        artifact_path = save_model_artifact(
            {
                "model": output.model,
                "preprocessor": output.preprocessor,
                "feature_names": output.feature_names,
            },
            filename=f"iforest_{machine_id}_{stamp}.joblib",
            models_dir=models_dir,
        )

        with get_session(database_url=database_url) as session:
            model_run = repo.create_model_run(
                session,
                machine_id=machine_id,
                model_name="isolation_forest",
                model_version=output.model_version,
                random_seed=output.random_seed,
                train_start=output.train_start,
                train_end=output.train_end,
                feature_schema_json={
                    "features": output.feature_names,
                    "window": window,
                    "sensors": [s for s in SENSOR_COLUMNS if s in df.columns],
                },
                metrics_json={
                    "baseline_count": output.baseline_count,
                    "evaluated_count": output.evaluated_count,
                    "anomaly_count": output.anomaly_count,
                    "threshold_exceedance_count": output.threshold_exceedance_count,
                    "contamination": output.contamination,
                    "score_threshold": output.score_threshold,
                },
                artifact_path=str(artifact_path),
            )

            anomaly_rows = [
                {
                    "machine_id": machine_id,
                    "reading_id": int(row["reading_id"]),
                    "model_run_id": model_run.id,
                    "timestamp": row["timestamp"].to_pydatetime(),
                    "anomaly_score": float(row["anomaly_score"]),
                    "is_anomaly": bool(row["is_anomaly"]),
                    "threshold_used": float(output.score_threshold),
                    "detector_version": output.model_version,
                    "review_status": "unreviewed",
                    "reviewer_notes": (
                        f"Threshold exceedances: {row['threshold_exceedances']}"
                        if row["threshold_exceedances"]
                        else None
                    ),
                }
                for _, row in output.scored_df.iterrows()
                if bool(row["is_anomaly"])
            ]
            persisted = (
                repo.bulk_create_anomalies(session, anomaly_rows)
                if anomaly_rows
                else []
            )

        return {
            "model_run_id": model_run.id,
            "machine_id": machine_id,
            "model_version": output.model_version,
            "random_seed": output.random_seed,
            "train_start": output.train_start,
            "train_end": output.train_end,
            "eval_start": output.eval_start,
            "eval_end": output.eval_end,
            "baseline_count": output.baseline_count,
            "evaluated_count": output.evaluated_count,
            "anomaly_count": output.anomaly_count,
            "persisted_anomalies": len(persisted),
            "threshold_exceedance_count": output.threshold_exceedance_count,
            "scored_df": output.scored_df,
            "artifact_path": str(artifact_path),
        }
    except AnomalyServiceError:
        raise
    except (
        AnomalyDetectorError,
        SQLAlchemyError,
        repo.RepositoryError,
        OSError,
        ValueError,
    ) as exc:
        raise AnomalyServiceError(f"Anomaly detection failed: {exc}") from exc


def list_machine_anomalies(
    machine_id: str,
    *,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Return stored anomaly rows for a machine."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            anomalies = repo.list_anomalies(
                session, machine_id=machine_id, only_flagged=True
            )
            return [
                {
                    "id": a.id,
                    "reading_id": a.reading_id,
                    "model_run_id": a.model_run_id,
                    "timestamp": a.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "anomaly_score": round(a.anomaly_score, 4),
                    "detector_version": a.detector_version,
                    "review_status": a.review_status,
                    "reviewer_notes": a.reviewer_notes or "",
                }
                for a in anomalies
            ]
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise AnomalyServiceError(f"Failed to load anomalies: {exc}") from exc


def list_filtered_anomalies(
    *,
    machine_id: str | None = None,
    sensor: str | None = None,
    start_ts: datetime | None = None,
    end_ts: datetime | None = None,
    review_status: str | None = None,
    only_flagged: bool = True,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Query persisted anomalies with machine, sensor, date, and review filters."""
    clean_machine = machine_id.strip() if machine_id and machine_id.strip() else None
    clean_sensor = sensor.strip() if sensor and sensor.strip() else None
    clean_status = review_status.strip() if review_status and review_status.strip() else None

    if clean_sensor is not None and clean_sensor not in SENSOR_COLUMNS:
        raise AnomalyServiceError(
            f"Invalid sensor filter '{clean_sensor}'. Expected one of: {', '.join(SENSOR_COLUMNS)}."
        )
    if clean_status is not None and clean_status not in VALID_REVIEW_STATUSES:
        raise AnomalyServiceError(
            f"Invalid review_status '{clean_status}'. Must be one of: {', '.join(VALID_REVIEW_STATUSES)}."
        )
    start_utc = _to_utc(start_ts)
    end_utc = _to_utc(end_ts)
    if start_utc is not None and end_utc is not None and end_utc < start_utc:
        raise AnomalyServiceError("end_ts must be on or after start_ts.")

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            anomalies = repo.list_anomalies(
                session,
                machine_id=clean_machine,
                start_ts=start_utc,
                end_ts=end_utc,
                review_status=clean_status,
                only_flagged=only_flagged,
            )
            if not anomalies:
                return []

            involved_machines = sorted({a.machine_id for a in anomalies})
            machine_cfg_map: dict[str, dict[str, Any] | None] = {}
            baseline_map: dict[str, dict[str, dict[str, float]]] = {}
            reading_map: dict[int, dict[str, Any]] = {}

            for m_id in involved_machines:
                mach = repo.get_machine(session, m_id)
                machine_cfg_map[m_id] = mach.sensor_config_json if mach else None
                m_readings = session.scalars(
                    select(SensorReading).where(SensorReading.machine_id == m_id)
                ).all()
                baseline_map[m_id] = _compute_baseline_sensor_stats(list(m_readings))
                for r in m_readings:
                    reading_map[r.id] = {
                        "temperature": r.temperature,
                        "vibration": r.vibration,
                        "voltage": r.voltage,
                        "current": r.current,
                        "rpm": r.rpm,
                        "load": r.load,
                    }

            status_labels = {
                "confirmed": "Confirmed Failure",
                "false_positive": "False Positive",
                "unreviewed": "Unreviewed Statistical Prediction",
            }
            results: list[dict[str, Any]] = []
            for a in anomalies:
                ts_utc = _to_utc(a.timestamp)
                score_val = (
                    round(float(a.anomaly_score), 4)
                    if a.anomaly_score is not None and math.isfinite(float(a.anomaly_score))
                    else None
                )
                reading_vals = reading_map.get(a.reading_id)
                explained = explain_flagged_anomaly(
                    anomaly_score=a.anomaly_score,
                    threshold_used=a.threshold_used,
                    reading_values=reading_vals,
                    sensor_config=machine_cfg_map.get(a.machine_id),
                    baseline_stats=baseline_map.get(a.machine_id),
                    reviewer_notes=a.reviewer_notes,
                )
                if clean_sensor is not None:
                    notes_lower = (a.reviewer_notes or "").lower()
                    if (
                        clean_sensor not in explained["contributing_sensors"]
                        and clean_sensor not in notes_lower
                    ):
                        continue

                results.append(
                    {
                        "id": a.id,
                        "machine_id": a.machine_id,
                        "reading_id": a.reading_id,
                        "model_run_id": a.model_run_id,
                        "timestamp": ts_utc,
                        "timestamp_str": (
                            ts_utc.strftime("%Y-%m-%d %H:%M:%S UTC") if ts_utc else "-"
                        ),
                        "anomaly_score": score_val,
                        "threshold_used": a.threshold_used,
                        "severity": explained["severity"],
                        "detector_version": a.detector_version,
                        "review_status": a.review_status,
                        "is_confirmed_failure": a.review_status == "confirmed",
                        "prediction_status": status_labels.get(
                            a.review_status, "Unreviewed Statistical Prediction"
                        ),
                        "contributing_sensors": explained["contributing_sensors"],
                        "threshold_exceedances": explained["threshold_exceedances"],
                        "explanation": explained["explanation"],
                        "reviewer_notes": a.reviewer_notes or "",
                    }
                )
            return results
    except AnomalyServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise AnomalyServiceError(f"Failed to filter anomalies: {exc}") from exc


def get_latest_model_run(
    *,
    model_name: str | None = None,
    machine_id: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any] | None:
    """Return metadata and persisted metrics for the newest matching ModelRun."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            runs = repo.list_model_runs(
                session, machine_id=machine_id, model_name=model_name
            )
            if not runs:
                return None
            latest = runs[0]
            return {
                "id": latest.id,
                "machine_id": latest.machine_id,
                "model_name": latest.model_name,
                "model_version": latest.model_version,
                "random_seed": latest.random_seed,
                "train_start": _to_utc(latest.train_start),
                "train_end": _to_utc(latest.train_end),
                "feature_schema": latest.feature_schema_json or {},
                "metrics": latest.metrics_json or {},
                "artifact_path": latest.artifact_path or "",
                "created_at": _to_utc(latest.created_at),
            }
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise AnomalyServiceError(f"Failed to load latest model run: {exc}") from exc


def review_anomaly(
    anomaly_id: int,
    *,
    review_status: str,
    reviewer_notes: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Update investigator review status ('confirmed', 'false_positive', 'unreviewed')."""
    allowed = {"unreviewed", "confirmed", "false_positive"}
    if review_status not in allowed:
        raise AnomalyServiceError(
            f"review_status must be one of: {', '.join(sorted(allowed))}"
        )
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            updated = repo.update_anomaly_review(
                session,
                anomaly_id,
                review_status=review_status,
                reviewer_notes=reviewer_notes,
            )
            return {
                "id": updated.id,
                "review_status": updated.review_status,
                "reviewer_notes": updated.reviewer_notes or "",
            }
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise AnomalyServiceError(f"Failed to update anomaly #{anomaly_id}: {exc}") from exc


def train_fault_classifier_from_db(
    *,
    machine_id: str | None = None,
    train_ratio: float = 0.85,
    gap_minutes: int = 0,
    window: int = 6,
    random_seed: int = DEFAULT_RANDOM_SEED,
    confidence_threshold: float = CLASSIFIER_UNCERTAIN_THRESHOLD,
    database_url: str | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Train time-aware Random Forest classifier on provenance-known readings."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            readings = repo.list_sensor_readings(session, machine_id=machine_id)
            imports = {imp.id: imp.source_label for imp in repo.list_data_imports(session)}

        labelled_rows = [
            r
            for r in readings
            if r.failure_label is not None and r.failure_label.strip() != ""
        ]
        if not labelled_rows:
            raise AnomalyServiceError(
                "No labelled readings with failure_label exist for classifier training."
            )

        sources = sorted(
            {imports.get(r.import_id, "unknown") for r in labelled_rows}
        )
        if "unknown" in sources:
            raise AnomalyServiceError(
                "Label provenance is missing for one or more readings."
            )
        provenance = ", ".join(sources)
        is_synthetic_only = sources == [SYNTHETIC_SOURCE_LABEL]

        df = pd.DataFrame(
            [
                {
                    "machine_id": r.machine_id,
                    "timestamp": (
                        r.timestamp.replace(tzinfo=UTC)
                        if r.timestamp.tzinfo is None
                        else r.timestamp.astimezone(UTC)
                    ),
                    "temperature": r.temperature,
                    "vibration": r.vibration,
                    "voltage": r.voltage,
                    "current": r.current,
                    "rpm": r.rpm,
                    "load": r.load,
                    "failure_label": r.failure_label,
                }
                for r in labelled_rows
            ]
        )

        output = train_time_aware_fault_classifier(
            df,
            provenance=provenance,
            is_synthetic_only=is_synthetic_only,
            train_ratio=train_ratio,
            gap_minutes=gap_minutes,
            window=window,
            random_seed=random_seed,
            confidence_threshold=confidence_threshold,
        )

        evaluation = evaluate_fault_classification(
            output.y_true,
            output.y_pred,
            output.y_proba,
            labels=output.classes,
            confidence_threshold=confidence_threshold,
        )

        predictions_df = output.test_df[
            ["machine_id", "timestamp", "failure_label"]
        ].copy()
        predictions_df = predictions_df.rename(columns={"failure_label": "actual_label"})
        predictions_df["predicted_fault"] = output.y_pred
        predictions_df["confidence"] = [round(float(c), 4) for c in output.confidence]
        predictions_df["gated_prediction"] = evaluation["gated_predictions"]

        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        scope = machine_id or "fleet"
        artifact_path = save_model_artifact(
            {
                "model": output.model,
                "preprocessor": output.preprocessor,
                "feature_names": output.feature_names,
                "classes": output.classes,
            },
            filename=f"rf_classifier_{scope}_{stamp}.joblib",
            models_dir=models_dir,
        )

        with get_session(database_url=database_url) as session:
            run = repo.create_model_run(
                session,
                machine_id=machine_id,
                model_name="random_forest",
                model_version=output.model_version,
                random_seed=output.random_seed,
                train_start=output.train_start,
                train_end=output.train_end,
                feature_schema_json={
                    "features": output.feature_names,
                    "classes": output.classes,
                    "window": window,
                },
                metrics_json={
                    "provenance": output.provenance,
                    "is_synthetic_only": output.is_synthetic_only,
                    "train_count": len(output.train_df),
                    "test_count": len(output.test_df),
                    "gap_minutes": output.gap_minutes,
                    "confidence_threshold": output.confidence_threshold,
                    "accuracy": evaluation["accuracy"],
                    "macro_precision": evaluation["macro_precision"],
                    "macro_recall": evaluation["macro_recall"],
                    "macro_f1": evaluation["macro_f1"],
                    "always_normal_baseline": evaluation["always_normal_baseline"],
                    "per_class_metrics": evaluation["per_class_metrics"],
                    "confusion_matrix": evaluation["confusion_matrix"],
                    "labels": evaluation["labels"],
                    "uncertain_count": evaluation["uncertain_count"],
                },
                artifact_path=str(artifact_path),
            )

        return {
            "model_run_id": run.id,
            "output": output,
            "evaluation": evaluation,
            "predictions_df": predictions_df,
            "artifact_path": str(artifact_path),
            "provenance": output.provenance,
            "is_synthetic_only": output.is_synthetic_only,
            "train_start": output.train_start,
            "train_end": output.train_end,
            "test_start": output.test_start,
            "test_end": output.test_end,
            "train_count": len(output.train_df),
            "test_count": len(output.test_df),
        }
    except AnomalyServiceError:
        raise
    except (
        FaultClassifierError,
        SQLAlchemyError,
        repo.RepositoryError,
        OSError,
        ValueError,
    ) as exc:
        raise AnomalyServiceError(f"Fault classifier training failed: {exc}") from exc
