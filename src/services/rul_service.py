"""Service orchestration for NASA C-MAPSS Remaining Useful Life (RUL) experiments."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from src.config import DEFAULT_RANDOM_SEED
from src.data.cmapss import CMAPSS_SOURCE_LABEL, CmapssDatasetError, load_cmapss_fd001
from src.database import repository as repo
from src.database.connection import get_session, init_db
from src.ml.rul_predictor import RulPredictorError, train_and_evaluate_rul_models


class RulServiceError(Exception):
    """Raised when C-MAPSS loading, RUL modeling, or persistence fails."""


def _to_utc(dt: datetime | None) -> datetime | None:
    """Normalize optional datetime to timezone-aware UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def run_cmapss_rul_pipeline(
    *,
    model_selection: str = "auto",
    rul_cap: int = 125,
    window: int = 5,
    val_ratio: float = 0.2,
    random_seed: int = DEFAULT_RANDOM_SEED,
    persist_run: bool = True,
    data_dir: Path | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Load verified FD001 dataset, train engine-separated RUL model, and optionally persist ModelRun."""
    try:
        dataset = load_cmapss_fd001(data_dir=data_dir, rul_cap=rul_cap)
        result = train_and_evaluate_rul_models(
            train_df=dataset["train_df"],
            test_df=dataset["test_df"],
            test_unit_rul=dataset["test_unit_rul"],
            model_selection=model_selection,
            window=window,
            val_ratio=val_ratio,
            random_seed=random_seed,
        )
    except (CmapssDatasetError, RulPredictorError) as exc:
        raise RulServiceError(str(exc)) from exc

    run_id: int | None = None
    if persist_run:
        test_m = result["final_test_metrics"]
        val_m = result["selected_val_metrics"]
        try:
            init_db(database_url=database_url)
            with get_session(database_url=database_url) as session:
                run = repo.create_model_run(
                    session,
                    machine_id=None,
                    model_name=f"rul_{result['selected_model_type']}",
                    model_version=f"cmapss-fd001-cap{rul_cap}",
                    random_seed=random_seed,
                    feature_schema_json={
                        "source_key": CMAPSS_SOURCE_LABEL,
                        "active_sensors": result["active_sensors"],
                        "dropped_sensors": result["dropped_sensors"],
                        "feature_count": len(result["feature_names"]),
                        "window": window,
                    },
                    metrics_json={
                        "source_key": CMAPSS_SOURCE_LABEL,
                        "dataset_name": dataset["provenance"]["dataset_name"],
                        "selected_model_type": result["selected_model_type"],
                        "rul_cap": rul_cap,
                        "train_units": result["train_unit_count"],
                        "test_units": dataset["provenance"]["test_units"],
                        "val_mae": val_m["mae"],
                        "val_rmse": val_m["rmse"],
                        "test_mae": test_m["mae"],
                        "test_rmse": test_m["rmse"],
                        "mean_prediction_error": test_m["mean_prediction_error"],
                        "nasa_asymmetric_score": test_m["nasa_asymmetric_score"],
                        "early_prediction_pct": test_m["early_prediction_pct"],
                        "late_prediction_pct": test_m["late_prediction_pct"],
                    },
                )
                run_id = run.id
        except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
            raise RulServiceError(f"Failed to persist RUL ModelRun: {exc}") from exc

    return {
        "model_run_id": run_id,
        "provenance": dataset["provenance"],
        "rul_cap": rul_cap,
        "window": window,
        **result,
    }


def list_rul_history(*, limit: int = 30, database_url: str | None = None) -> list[dict[str, Any]]:
    """Return persisted C-MAPSS RUL evaluation history newest first."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            runs = repo.list_model_runs(session)

        history: list[dict[str, Any]] = []
        for run in runs:
            if not run.model_name.startswith("rul_"):
                continue
            m = run.metrics_json or {}
            history.append(
                {
                    "run_id": run.id,
                    "created_at": (
                        _to_utc(run.created_at).strftime("%Y-%m-%d %H:%M UTC")
                        if run.created_at
                        else "-"
                    ),
                    "model_name": run.model_name,
                    "model_version": run.model_version,
                    "rul_cap": m.get("rul_cap"),
                    "test_mae": m.get("test_mae"),
                    "test_rmse": m.get("test_rmse"),
                    "mean_error": m.get("mean_prediction_error"),
                    "nasa_score": m.get("nasa_asymmetric_score"),
                    "early_pct": m.get("early_prediction_pct"),
                }
            )
            if len(history) >= limit:
                break
        return history
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise RulServiceError(f"Failed to load RUL history: {exc}") from exc


def get_unit_degradation_series(
    test_scored_df: pd.DataFrame, unit_id: int
) -> pd.DataFrame:
    """Extract sorted cycle-wise predicted vs true RUL trajectory for a single engine unit."""
    sub = test_scored_df[test_scored_df["unit_id"] == unit_id].copy()
    return sub.sort_values("cycle", ascending=True).reset_index(drop=True)
