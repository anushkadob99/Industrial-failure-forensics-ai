"""Phase 4 tests: NASA C-MAPSS FD001 loader, engine separation, PHM08 RUL metrics, and UI."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.config import BASE_DIR
from src.data.cmapss import CMAPSS_SOURCE_LABEL, CmapssDatasetError, load_cmapss_fd001
from src.ml.rul_predictor import (
    RulPredictorError,
    compute_rul_metrics,
    select_informative_cmapss_sensors,
    split_train_val_by_engine,
    train_and_evaluate_rul_models,
)
from src.services import rul_service


def test_cmapss_fd001_loader_verifies_checksums_and_rejects_missing(tmp_path: Path) -> None:
    """Verified NASA C-MAPSS FD001 loads exact row/unit counts cleanly and rejects tamper."""
    ds = load_cmapss_fd001()
    prov = ds["provenance"]
    assert prov["source_key"] == CMAPSS_SOURCE_LABEL
    assert prov["train_units"] == 100
    assert prov["train_rows"] == 20631
    assert prov["test_units"] == 100
    assert prov["test_rows"] == 13096
    assert len(ds["test_unit_rul"]) == 100
    assert all(info["checksum_verified"] for info in prov["files"].values())

    with pytest.raises(CmapssDatasetError, match="missing"):
        load_cmapss_fd001(data_dir=tmp_path)


def test_engine_wise_split_is_disjoint_and_single_cycle_rejected() -> None:
    """Engine holdout never leaks the same unit across splits and refuses 1-row inputs."""
    ds = load_cmapss_fd001()
    tr, va = split_train_val_by_engine(ds["train_df"], val_ratio=0.2, random_seed=42)
    tr_units = set(tr["unit_id"].unique())
    va_units = set(va["unit_id"].unique())
    assert tr_units.isdisjoint(va_units)
    assert len(va_units) == 20
    assert len(tr_units) == 80

    kept, dropped = select_informative_cmapss_sensors(tr)
    assert "sensor_1" in dropped and "sensor_18" in dropped
    assert len(kept) >= 12

    one_cycle_test = ds["test_df"].groupby("unit_id").head(1).copy()
    with pytest.raises(RulPredictorError, match="at least 5 cycles"):
        train_and_evaluate_rul_models(
            train_df=ds["train_df"],
            test_df=one_cycle_test,
            test_unit_rul=ds["test_unit_rul"],
        )


def test_nasa_asymmetric_score_penalizes_late_predictions_more_than_early() -> None:
    """PHM08 asymmetric score assigns strictly larger penalty to +10 late error than -10 early."""
    early = compute_rul_metrics([50.0], [40.0])  # d = -10
    late = compute_rul_metrics([50.0], [60.0])  # d = +10
    assert early["mae"] == late["mae"] == 10.0
    assert late["nasa_asymmetric_score"] > early["nasa_asymmetric_score"]
    assert early["early_prediction_pct"] == 100.0
    assert late["late_prediction_pct"] == 100.0


def test_rul_service_trains_compares_and_persists_history(temp_db_url: str) -> None:
    """FD001 pipeline compares HistGBR vs RF, produces credible RUL errors, and saves ModelRun."""
    res = rul_service.run_cmapss_rul_pipeline(
        model_selection="auto",
        rul_cap=125,
        persist_run=True,
        database_url=temp_db_url,
    )
    assert res["model_run_id"] is not None
    assert len(res["candidate_comparison"]) == 2
    assert set(res["train_split_units"]).isdisjoint(set(res["val_holdout_units"]))
    assert 5.0 < res["final_test_metrics"]["mae"] < 25.0
    assert 5.0 < res["final_test_metrics"]["rmse"] < 35.0
    assert len(res["unit_summary_df"]) == 100

    traj = rul_service.get_unit_degradation_series(res["test_scored_df"], 1)
    assert not traj.empty
    assert traj["cycle"].is_monotonic_increasing

    hist = rul_service.list_rul_history(database_url=temp_db_url)
    assert len(hist) == 1
    assert hist[0]["test_mae"] == res["final_test_metrics"]["mae"]


def test_rul_prediction_page_renders_in_apptest(
    monkeypatch, temp_db_url: str
) -> None:
    """Remaining Useful Life Prediction page boots cleanly and shows FD001 evaluation."""
    monkeypatch.setenv("DATABASE_URL", temp_db_url)
    page_path = str(BASE_DIR / "dashboard" / "pages" / "rul_prediction.py")
    at = AppTest.from_file(page_path, default_timeout=45).run()
    assert not at.exception
    assert any("Remaining Useful Life" in t.value for t in at.title)
    assert any("NASA C-MAPSS FD001" in i.value for i in at.info)
