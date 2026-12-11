"""Service orchestration for anomaly detection, persistence, and review."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from src.config import (
    CLASSIFIER_UNCERTAIN_THRESHOLD,
    DEFAULT_RANDOM_SEED,
    SENSOR_COLUMNS,
)
from src.data.synthetic_generator import SYNTHETIC_SOURCE_LABEL
from src.database import repository as repo
from src.database.connection import get_session, init_db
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


class AnomalyServiceError(Exception):
    """Raised when anomaly detection or review persistence fails."""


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
