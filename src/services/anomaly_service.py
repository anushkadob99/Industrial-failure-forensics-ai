"""Service orchestration for anomaly detection, persistence, and review."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from src.config import DEFAULT_RANDOM_SEED, SENSOR_COLUMNS
from src.database import repository as repo
from src.database.connection import get_session, init_db
from src.ml.anomaly_detector import (
    AnomalyDetectorError,
    run_chronological_isolation_forest,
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
