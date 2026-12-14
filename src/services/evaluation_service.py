"""Phase 1 benchmark & ML evaluation orchestration with strict provenance isolation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from src.config import (
    CLASSIFIER_UNCERTAIN_THRESHOLD,
    DEFAULT_RANDOM_SEED,
    SENSOR_COLUMNS,
)
from src.data.benchmarks import (
    AI4I_FEATURE_COLUMNS,
    AI4I_SOURCE_LABEL,
    BenchmarkDatasetError,
    load_ai4i2020_benchmark,
    summarize_ai4i_dataset,
)
from src.data.synthetic_generator import SYNTHETIC_SOURCE_LABEL
from src.database import repository as repo
from src.database.connection import get_session, init_db
from src.database.models import DataImport, SensorReading
from src.ml.anomaly_detector import (
    AnomalyDetectorError,
    evaluate_anomaly_detection_against_labels,
    run_chronological_isolation_forest,
)
from src.ml.evaluation import evaluate_fault_classification
from src.ml.preprocessing import (
    BaselinePreprocessor,
    PreprocessingError,
    analyze_training_outliers,
    build_past_only_features,
    deduplicate_rows,
    ensure_chronological_order,
    inspect_dataset_preprocessing,
    select_informative_features,
)

SOURCE_PUBLIC_BENCHMARK_AI4I = AI4I_SOURCE_LABEL
SOURCE_SYNTHETIC_DEMO = SYNTHETIC_SOURCE_LABEL
SOURCE_UPLOADED_CSV = "uploaded_csv"

SOURCE_DISPLAY_LABELS: dict[str, str] = {
    SOURCE_PUBLIC_BENCHMARK_AI4I: "Public Benchmark — AI4I 2020 (UCI ID 601, CC BY 4.0)",
    SOURCE_SYNTHETIC_DEMO: "Synthetic Demo Dataset (source_label='synthetic_demo')",
    SOURCE_UPLOADED_CSV: "Uploaded CSV Data (non-synthetic user imports)",
}


class EvaluationServiceError(Exception):
    """Raised when benchmark or database model evaluation cannot run cleanly."""


def _to_utc(dt: datetime | None) -> datetime | None:
    """Normalize optional datetime to timezone-aware UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def list_available_evaluation_sources(
    *,
    database_url: str | None = None,
    ai4i_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Inventory separated evaluation sources without mixing synthetic, uploaded, and benchmark data."""
    sources: list[dict[str, Any]] = []

    try:
        ai4i_meta = summarize_ai4i_dataset(ai4i_path)
        sources.append(
            {
                "source_key": SOURCE_PUBLIC_BENCHMARK_AI4I,
                "display_name": SOURCE_DISPLAY_LABELS[SOURCE_PUBLIC_BENCHMARK_AI4I],
                "available": True,
                "total_rows": ai4i_meta["row_count"],
                "labelled_rows": ai4i_meta["row_count"],
                "failure_rows": ai4i_meta["failure_count"],
                "provenance_badge": "PUBLIC BENCHMARK (CC BY 4.0)",
                "provenance_meta": ai4i_meta,
                "status_note": (
                    f"SHA-256 verified ({ai4i_meta['row_count']:,} rows, "
                    f"{ai4i_meta['failure_count']} failures)"
                ),
            }
        )
    except BenchmarkDatasetError as exc:
        sources.append(
            {
                "source_key": SOURCE_PUBLIC_BENCHMARK_AI4I,
                "display_name": SOURCE_DISPLAY_LABELS[SOURCE_PUBLIC_BENCHMARK_AI4I],
                "available": False,
                "total_rows": 0,
                "labelled_rows": 0,
                "failure_rows": 0,
                "provenance_badge": "PUBLIC BENCHMARK (UNAVAILABLE)",
                "provenance_meta": {},
                "status_note": str(exc),
            }
        )

    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            syn_total = int(
                session.scalar(
                    select(func.count(SensorReading.id))
                    .join(DataImport, SensorReading.import_id == DataImport.id)
                    .where(DataImport.source_label == SYNTHETIC_SOURCE_LABEL)
                )
                or 0
            )
            syn_labelled = int(
                session.scalar(
                    select(func.count(SensorReading.id))
                    .join(DataImport, SensorReading.import_id == DataImport.id)
                    .where(
                        DataImport.source_label == SYNTHETIC_SOURCE_LABEL,
                        SensorReading.failure_label.is_not(None),
                        SensorReading.failure_label != "",
                    )
                )
                or 0
            )
            up_total = int(
                session.scalar(
                    select(func.count(SensorReading.id))
                    .join(DataImport, SensorReading.import_id == DataImport.id)
                    .where(
                        DataImport.source_label.not_in(
                            [SYNTHETIC_SOURCE_LABEL, "synthetic"]
                        )
                    )
                )
                or 0
            )
            up_labelled = int(
                session.scalar(
                    select(func.count(SensorReading.id))
                    .join(DataImport, SensorReading.import_id == DataImport.id)
                    .where(
                        DataImport.source_label.not_in(
                            [SYNTHETIC_SOURCE_LABEL, "synthetic"]
                        ),
                        SensorReading.failure_label.is_not(None),
                        SensorReading.failure_label != "",
                    )
                )
                or 0
            )
            upload_files = list(
                session.scalars(
                    select(DataImport.filename).where(
                        DataImport.source_label.not_in(
                            [SYNTHETIC_SOURCE_LABEL, "synthetic"]
                        )
                    )
                ).all()
            )
    except (SQLAlchemyError, OSError, ValueError) as exc:
        raise EvaluationServiceError(f"Failed to inventory DB sources: {exc}") from exc

    sources.append(
        {
            "source_key": SOURCE_SYNTHETIC_DEMO,
            "display_name": SOURCE_DISPLAY_LABELS[SOURCE_SYNTHETIC_DEMO],
            "available": syn_labelled >= 30,
            "total_rows": syn_total,
            "labelled_rows": syn_labelled,
            "failure_rows": None,
            "provenance_badge": "SYNTHETIC DEMO",
            "provenance_meta": {"source_label": SYNTHETIC_SOURCE_LABEL},
            "status_note": (
                f"{syn_labelled:,} labelled rows ({syn_total:,} total synthetic readings)"
                if syn_total > 0
                else "No synthetic demo readings seeded yet."
            ),
        }
    )
    sources.append(
        {
            "source_key": SOURCE_UPLOADED_CSV,
            "display_name": SOURCE_DISPLAY_LABELS[SOURCE_UPLOADED_CSV],
            "available": up_labelled >= 30,
            "total_rows": up_total,
            "labelled_rows": up_labelled,
            "failure_rows": None,
            "provenance_badge": "UPLOADED CSV",
            "provenance_meta": {"filenames": upload_files},
            "status_note": (
                f"{up_labelled:,} labelled rows across {len(upload_files)} import(s)"
                if up_total > 0
                else "No uploaded CSV readings in SQLite yet (upload via CSV Upload & Preview)."
            ),
        }
    )
    return sources


def _load_db_readings_for_source(
    source_key: str,
    *,
    database_url: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load strictly filtered DB SensorReadings for either synthetic_demo or uploaded_csv."""
    init_db(database_url=database_url)
    with get_session(database_url=database_url) as session:
        stmt = (
            select(SensorReading, DataImport.filename, DataImport.source_label)
            .join(DataImport, SensorReading.import_id == DataImport.id)
            .order_by(SensorReading.timestamp.asc(), SensorReading.id.asc())
        )
        if source_key == SOURCE_SYNTHETIC_DEMO:
            stmt = stmt.where(DataImport.source_label == SYNTHETIC_SOURCE_LABEL)
        elif source_key == SOURCE_UPLOADED_CSV:
            stmt = stmt.where(
                DataImport.source_label.not_in([SYNTHETIC_SOURCE_LABEL, "synthetic"])
            )
        else:
            raise EvaluationServiceError(f"Unsupported DB evaluation source: '{source_key}'.")

        rows = session.execute(stmt).all()

    if not rows:
        if source_key == SOURCE_UPLOADED_CSV:
            raise EvaluationServiceError(
                "No uploaded CSV readings exist in SQLite. Upload a CSV via CSV Upload & Preview first."
            )
        raise EvaluationServiceError(
            "No synthetic_demo readings exist in SQLite. Seed the demo dataset first."
        )

    records: list[dict[str, Any]] = []
    filenames: set[str] = set()
    db_source_labels: set[str] = set()
    for reading, filename, imp_source in rows:
        filenames.add(filename)
        db_source_labels.add(imp_source)
        records.append(
            {
                "reading_id": reading.id,
                "machine_id": reading.machine_id,
                "timestamp": _to_utc(reading.timestamp),
                "temperature": reading.temperature,
                "vibration": reading.vibration,
                "voltage": reading.voltage,
                "current": reading.current,
                "rpm": reading.rpm,
                "load": reading.load,
                "failure_label": (
                    reading.failure_label.strip()
                    if isinstance(reading.failure_label, str)
                    else reading.failure_label
                ),
            }
        )

    df = pd.DataFrame(records)
    df = df[df["failure_label"].notna() & (df["failure_label"] != "")].reset_index(drop=True)
    if len(df) < 30:
        raise EvaluationServiceError(
            f"Source '{source_key}' contains only {len(df)} labelled rows with 'failure_label'; "
            "at least 30 labelled rows are required for chronological train/test evaluation."
        )

    df["binary_label"] = np.where(df["failure_label"] == "normal", "normal", "failure")
    df["failure_mode_label"] = df["failure_label"]
    meta = {
        "source_key": source_key,
        "dataset_name": SOURCE_DISPLAY_LABELS[source_key],
        "source_labels_in_db": sorted(db_source_labels),
        "filenames": sorted(filenames),
        "is_public_benchmark": False,
        "is_synthetic_demo": source_key == SOURCE_SYNTHETIC_DEMO,
        "row_count": len(df),
    }
    return df, meta


def _build_grouped_past_features(
    df: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...],
    window: int,
) -> pd.DataFrame:
    """Build past-only features within each machine_id independently."""
    if "machine_id" not in df.columns:
        feats, _ = build_past_only_features(df, sensor_cols=feature_cols, window=window)
        return feats

    parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("machine_id", sort=False):
        feats, _ = build_past_only_features(grp, sensor_cols=feature_cols, window=window)
        feats.index = grp.index
        parts.append(feats)
    return pd.concat(parts).sort_index()


def run_benchmark_evaluation_suite(
    *,
    source_key: str = SOURCE_PUBLIC_BENCHMARK_AI4I,
    target_mode: str = "binary",
    train_ratio: float = 0.75,
    gap_rows: int = 0,
    window: int = 6,
    contamination: float = 0.035,
    random_seed: int = DEFAULT_RANDOM_SEED,
    confidence_threshold: float = CLASSIFIER_UNCERTAIN_THRESHOLD,
    persist_runs: bool = True,
    database_url: str | None = None,
    ai4i_path: Path | None = None,
) -> dict[str, Any]:
    """Run leakage-free preprocessing + supervised RF & unsupervised IF evaluation."""
    if target_mode not in {"binary", "multiclass"}:
        raise EvaluationServiceError("target_mode must be 'binary' or 'multiclass'.")
    if not 0.5 <= train_ratio <= 0.9:
        raise EvaluationServiceError("train_ratio must be between 0.50 and 0.90.")
    if gap_rows < 0:
        raise EvaluationServiceError("gap_rows cannot be negative.")
    if window < 2:
        raise EvaluationServiceError("window must be at least 2.")

    try:
        if source_key == SOURCE_PUBLIC_BENCHMARK_AI4I:
            raw_df, provenance_meta = load_ai4i2020_benchmark(ai4i_path)
            base_cols = AI4I_FEATURE_COLUMNS
            dedup_keys = ["udi"]
        elif source_key in {SOURCE_SYNTHETIC_DEMO, SOURCE_UPLOADED_CSV}:
            raw_df, provenance_meta = _load_db_readings_for_source(
                source_key, database_url=database_url
            )
            base_cols = SENSOR_COLUMNS
            dedup_keys = ["machine_id", "timestamp"]
        else:
            raise EvaluationServiceError(f"Unknown evaluation source '{source_key}'.")
    except (BenchmarkDatasetError, SQLAlchemyError) as exc:
        raise EvaluationServiceError(str(exc)) from exc

    active_base_cols = tuple(
        c for c in base_cols if c in raw_df.columns and raw_df[c].notna().any()
    )
    if not active_base_cols:
        raise EvaluationServiceError("No usable numeric feature columns found in dataset.")

    target_col = "binary_label" if target_mode == "binary" else "failure_mode_label"
    try:
        # 1. Pre-split integrity inspection & deduplication
        pre_audit = inspect_dataset_preprocessing(
            raw_df,
            feature_cols=active_base_cols,
            subset_key_cols=dedup_keys,
        )
        dedup_df, duplicates_removed = deduplicate_rows(raw_df, subset_cols=dedup_keys)
        ordered = ensure_chronological_order(dedup_df).sort_values("timestamp").reset_index(
            drop=True
        )
    except PreprocessingError as exc:
        raise EvaluationServiceError(f"Preprocessing inspection failed: {exc}") from exc

    # 2. Strict chronological cut with global train_max < test_min invariant
    unique_ts = ordered["timestamp"].drop_duplicates().reset_index(drop=True)
    if len(unique_ts) < 10:
        raise EvaluationServiceError(
            "Dataset requires at least 10 distinct timestamps for leakage-free chronological splitting."
        )
    cutoff_idx = max(1, min(len(unique_ts) - 2, int(len(unique_ts) * train_ratio) - 1))
    cutoff_ts = unique_ts.iloc[cutoff_idx]
    test_start_idx = min(len(unique_ts) - 1, cutoff_idx + 1 + gap_rows)
    eval_floor_ts = unique_ts.iloc[test_start_idx]

    train_df = ordered[ordered["timestamp"] <= cutoff_ts].copy()
    test_df = ordered[ordered["timestamp"] >= eval_floor_ts].copy()

    if len(train_df) < 20 or len(test_df) < 10:
        raise EvaluationServiceError(
            f"Chronological split produced insufficient rows (train={len(train_df)}, test={len(test_df)})."
        )
    if train_df["timestamp"].max() >= test_df["timestamp"].min():
        raise EvaluationServiceError(
            "Chronological split guard failed: training timestamps must precede test timestamps."
        )

    y_train_series = train_df[target_col].astype(str).str.strip()
    if y_train_series.nunique() < 2:
        raise EvaluationServiceError(
            f"Training split contains only {y_train_series.nunique()} class ({y_train_series.unique().tolist()}); "
            "adjust train_ratio so at least 2 classes appear in training."
        )

    # 3. Leakage-free past-only features computed independently inside train and test
    train_sorted = train_df.sort_values(
        ["machine_id", "timestamp"] if "machine_id" in train_df.columns else ["timestamp"]
    ).reset_index(drop=True)
    test_sorted = test_df.sort_values(
        ["machine_id", "timestamp"] if "machine_id" in test_df.columns else ["timestamp"]
    ).reset_index(drop=True)

    try:
        x_train_raw = _build_grouped_past_features(
            train_sorted, feature_cols=active_base_cols, window=window
        )
        x_test_raw = _build_grouped_past_features(
            test_sorted, feature_cols=active_base_cols, window=window
        )
        selected_features, dropped_features = select_informative_features(
            x_train_raw, list(x_train_raw.columns)
        )
        outlier_report = analyze_training_outliers(train_sorted, active_base_cols)

        preprocessor = BaselinePreprocessor()
        x_train = preprocessor.fit_transform(x_train_raw[selected_features])
        x_test = preprocessor.transform(x_test_raw[selected_features])
    except PreprocessingError as exc:
        raise EvaluationServiceError(f"Feature engineering/scaling failed: {exc}") from exc

    # 4. Supervised Random Forest Classifier evaluation
    rf_model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=random_seed,
    )
    y_train_list = train_sorted[target_col].astype(str).str.strip().tolist()
    y_test_list = test_sorted[target_col].astype(str).str.strip().tolist()
    rf_model.fit(x_train, y_train_list)

    rf_pred = [str(lbl) for lbl in rf_model.predict(x_test)]
    rf_proba = rf_model.predict_proba(x_test)
    rf_classes = [str(c) for c in rf_model.classes_]
    all_eval_labels = sorted(set(rf_classes) | set(y_test_list) | set(rf_pred))

    rf_evaluation = evaluate_fault_classification(
        y_test_list,
        rf_pred,
        rf_proba,
        labels=all_eval_labels,
        confidence_threshold=confidence_threshold,
    )

    feature_importance_rows = sorted(
        [
            {"feature": feat, "importance": round(float(imp), 4)}
            for feat, imp in zip(selected_features, rf_model.feature_importances_, strict=True)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    # 5. Unsupervised Isolation Forest evaluation (baseline fit uses ZERO labels)
    # Reuse identical baseline cutoff <= cutoff_ts and evaluate strictly on >= eval_floor_ts
    iforest_input_df = pd.concat([train_sorted, test_sorted], ignore_index=True)
    try:
        iso_out = run_chronological_isolation_forest(
            iforest_input_df,
            split_time=cutoff_ts.to_pydatetime(),
            contamination=contamination,
            random_seed=random_seed,
            window=window,
            score_threshold=0.0,
            sensor_cols=active_base_cols,
        )
        # Filter to eval_floor_ts in case gap_rows>0 skipped intermediate timestamps
        scored_eval_df = iso_out.scored_df[
            iso_out.scored_df["timestamp"] >= eval_floor_ts
        ].copy()
        iso_eval = evaluate_anomaly_detection_against_labels(
            scored_eval_df,
            label_col=target_col,
            normal_label="normal",
        )
    except AnomalyDetectorError as exc:
        raise EvaluationServiceError(f"Unsupervised Isolation Forest evaluation failed: {exc}") from exc

    train_start_dt = _to_utc(train_sorted["timestamp"].min().to_pydatetime())
    train_end_dt = _to_utc(train_sorted["timestamp"].max().to_pydatetime())
    test_start_dt = _to_utc(test_sorted["timestamp"].min().to_pydatetime())
    test_end_dt = _to_utc(test_sorted["timestamp"].max().to_pydatetime())

    preprocessing_summary = {
        "total_rows_raw": pre_audit["total_rows"],
        "duplicates_removed": duplicates_removed,
        "total_missing_cells": pre_audit["total_missing_cells"],
        "missing_values_by_column": pre_audit["missing_values_by_column"],
        "constant_columns_detected": pre_audit["constant_columns"],
        "base_feature_count": len(active_base_cols),
        "engineered_feature_count": len(x_train_raw.columns),
        "selected_feature_count": len(selected_features),
        "dropped_features": dropped_features,
        "outlier_analysis_train_only": outlier_report,
        "scaler_metadata": preprocessor.metadata(),
        "split_proof": {
            "train_count": len(train_sorted),
            "test_count": len(test_sorted),
            "gap_rows": int(gap_rows),
            "train_end": train_end_dt.isoformat() if train_end_dt else "",
            "test_start": test_start_dt.isoformat() if test_start_dt else "",
            "test_end": test_end_dt.isoformat() if test_end_dt else "",
            "leakage_free_verified": bool(train_end_dt and test_start_dt and train_end_dt < test_start_dt),
        },
        "train_class_counts": {
            str(k): int(v) for k, v in pd.Series(y_train_list).value_counts().items()
        },
        "test_class_counts": {
            str(k): int(v) for k, v in pd.Series(y_test_list).value_counts().items()
        },
    }

    rf_run_id: int | None = None
    iforest_run_id: int | None = None
    if persist_runs:
        try:
            init_db(database_url=database_url)
            with get_session(database_url=database_url) as session:
                rf_bin = rf_evaluation.get("binary_fault_detection") or {}
                rf_run = repo.create_model_run(
                    session,
                    machine_id=None,
                    model_name="random_forest",
                    model_version=f"rf-eval-{target_mode}",
                    random_seed=random_seed,
                    train_start=train_start_dt,
                    train_end=train_end_dt,
                    feature_schema_json={
                        "source_key": source_key,
                        "provenance_name": provenance_meta.get("dataset_name"),
                        "target_mode": target_mode,
                        "base_features": list(active_base_cols),
                        "selected_features": selected_features,
                        "window": window,
                    },
                    metrics_json={
                        "evaluation_kind": "supervised_classification",
                        "source_key": source_key,
                        "provenance": provenance_meta.get("dataset_name"),
                        "is_synthetic_only": source_key == SOURCE_SYNTHETIC_DEMO,
                        "is_public_benchmark": source_key == SOURCE_PUBLIC_BENCHMARK_AI4I,
                        "target_mode": target_mode,
                        "train_count": len(train_sorted),
                        "test_count": len(test_sorted),
                        "accuracy": rf_evaluation["accuracy"],
                        "macro_precision": rf_evaluation["macro_precision"],
                        "macro_recall": rf_evaluation["macro_recall"],
                        "macro_f1": rf_evaluation["macro_f1"],
                        "macro_fpr": rf_evaluation["macro_fpr"],
                        "macro_fnr": rf_evaluation["macro_fnr"],
                        "fpr": rf_bin.get("fpr", rf_evaluation["macro_fpr"]),
                        "fnr": rf_bin.get("fnr", rf_evaluation["macro_fnr"]),
                        "binary_fault_detection": rf_bin,
                        "per_class_metrics": rf_evaluation["per_class_metrics"],
                        "confusion_matrix": rf_evaluation["confusion_matrix"],
                        "labels": rf_evaluation["labels"],
                        "always_normal_baseline": rf_evaluation["always_normal_baseline"],
                        "uncertain_count": rf_evaluation["uncertain_count"],
                    },
                )
                rf_run_id = rf_run.id

                if_run = repo.create_model_run(
                    session,
                    machine_id=None,
                    model_name="isolation_forest",
                    model_version=f"iforest-eval-{target_mode}",
                    random_seed=random_seed,
                    train_start=train_start_dt,
                    train_end=train_end_dt,
                    feature_schema_json={
                        "source_key": source_key,
                        "provenance_name": provenance_meta.get("dataset_name"),
                        "target_mode": target_mode,
                        "base_features": list(active_base_cols),
                        "engineered_features": iso_out.feature_names,
                        "window": window,
                    },
                    metrics_json={
                        "evaluation_kind": "unsupervised_anomaly_detection",
                        "source_key": source_key,
                        "provenance": provenance_meta.get("dataset_name"),
                        "is_synthetic_only": source_key == SOURCE_SYNTHETIC_DEMO,
                        "is_public_benchmark": source_key == SOURCE_PUBLIC_BENCHMARK_AI4I,
                        "target_mode": target_mode,
                        "train_count": int(iso_out.baseline_count),
                        "test_count": len(scored_eval_df),
                        "contamination": contamination,
                        "accuracy": iso_eval.get("accuracy"),
                        "precision": iso_eval.get("precision"),
                        "recall": iso_eval.get("recall"),
                        "f1": iso_eval.get("f1"),
                        "fpr": iso_eval.get("fpr"),
                        "fnr": iso_eval.get("fnr"),
                        "specificity": iso_eval.get("specificity"),
                        "roc_auc": iso_eval.get("roc_auc"),
                        "score_separation": iso_eval.get("score_separation"),
                        "confusion_matrix": iso_eval.get("confusion_matrix"),
                    },
                )
                iforest_run_id = if_run.id
        except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
            raise EvaluationServiceError(f"Failed to persist evaluation model runs: {exc}") from exc

    return {
        "source_key": source_key,
        "provenance": provenance_meta,
        "target_mode": target_mode,
        "preprocessing": preprocessing_summary,
        "supervised_random_forest": {
            "model_run_id": rf_run_id,
            "model_role": "Supervised Fault Classifier (trained with labels on earlier rows)",
            "evaluation": rf_evaluation,
            "feature_importances": feature_importance_rows[:12],
        },
        "unsupervised_isolation_forest": {
            "model_run_id": iforest_run_id,
            "model_role": "Unsupervised Anomaly Detector (fit WITHOUT labels on earlier rows)",
            "contamination": contamination,
            "evaluation": iso_eval,
        },
    }


def list_evaluation_history(
    *,
    source_key: str | None = None,
    limit: int = 50,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Return persisted ModelRun evaluation history cleanly separated by source provenance."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            runs = repo.list_model_runs(session)

        history: list[dict[str, Any]] = []
        for run in runs:
            metrics = run.metrics_json or {}
            schema = run.feature_schema_json or {}
            run_source = (
                metrics.get("source_key")
                or schema.get("source_key")
                or (
                    SOURCE_SYNTHETIC_DEMO
                    if metrics.get("is_synthetic_only")
                    else str(metrics.get("provenance") or "legacy_run")
                )
            )
            if source_key is not None and run_source != source_key:
                continue

            is_rf = run.model_name == "random_forest"
            history.append(
                {
                    "run_id": run.id,
                    "created_at": (
                        _to_utc(run.created_at).strftime("%Y-%m-%d %H:%M UTC")
                        if run.created_at
                        else "-"
                    ),
                    "source_key": run_source,
                    "provenance": metrics.get("provenance") or schema.get("provenance_name") or run_source,
                    "model_name": run.model_name,
                    "model_version": run.model_version,
                    "target_mode": metrics.get("target_mode") or schema.get("target_mode") or "-",
                    "train_count": metrics.get("train_count") or metrics.get("baseline_count"),
                    "test_count": metrics.get("test_count") or metrics.get("evaluated_count"),
                    "accuracy": metrics.get("accuracy"),
                    "precision": (
                        metrics.get("macro_precision") if is_rf else metrics.get("precision")
                    ),
                    "recall": metrics.get("macro_recall") if is_rf else metrics.get("recall"),
                    "f1": metrics.get("macro_f1") if is_rf else metrics.get("f1"),
                    "fpr": metrics.get("fpr") if metrics.get("fpr") is not None else metrics.get("macro_fpr"),
                    "fnr": metrics.get("fnr") if metrics.get("fnr") is not None else metrics.get("macro_fnr"),
                    "roc_auc": metrics.get("roc_auc"),
                }
            )
            if len(history) >= limit:
                break
        return history
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise EvaluationServiceError(f"Failed to load evaluation history: {exc}") from exc
