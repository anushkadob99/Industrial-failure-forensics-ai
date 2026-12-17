"""Verified NASA C-MAPSS FD001 dataset adapter (isolated from 6-channel machine DB schema)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import BASE_DIR

CMAPSS_DIR: Path = BASE_DIR / "data" / "benchmarks" / "cmapss"
CMAPSS_SOURCE_LABEL: str = "nasa_cmapss_fd001"

CMAPSS_COLUMNS: tuple[str, ...] = (
    "unit_id",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
    *(f"sensor_{i}" for i in range(1, 22)),
)

CMAPSS_SENSOR_COLUMNS: tuple[str, ...] = tuple(f"sensor_{i}" for i in range(1, 22))

CMAPSS_EXPECTED_LF_SHA256: dict[str, str] = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "readme.txt": "4f5270554b775c67e73aff383c5436fd329d6e4cc3d3a116913276fae511269b",
}

CMAPSS_PROVENANCE_META: dict[str, Any] = {
    "source_key": CMAPSS_SOURCE_LABEL,
    "dataset_name": "NASA C-MAPSS Turbofan Engine Degradation Simulation (FD001)",
    "maintainer": "NASA Ames Prognostics Center of Excellence (PCoE)",
    "reference": (
        "Saxena, Goebel, Simon, Eklund (PHM08, 2008): "
        "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"
    ),
    "operating_conditions": "1 (Sea Level)",
    "fault_modes": "1 (High-Pressure Compressor Degradation)",
    "usage_rights": "Public NASA Prognostics Data Repository research benchmark (attribution required)",
    "limitation_note": (
        "Simulated aircraft turbofan degradation benchmark (FD001, single regime/fault mode). "
        "Kept separate from plant telemetry schema; RUL estimates are model/dataset-dependent "
        "and require asset-specific run-to-failure calibration before real machine deployment."
    ),
}


class CmapssDatasetError(ValueError):
    """Raised when NASA C-MAPSS FD001 files are missing, corrupted, or malformed."""


def compute_canonical_lf_sha256(file_path: Path) -> str:
    """Compute SHA-256 on LF-normalized text so CRLF/LF checkouts verify uniformly."""
    raw = file_path.read_bytes()
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def verify_cmapss_fd001_files(
    data_dir: Path | None = None,
    *,
    verify_checksums: bool = True,
) -> dict[str, dict[str, Any]]:
    """Verify presence and canonical SHA-256 digests of FD001 benchmark files."""
    target_dir = (data_dir or CMAPSS_DIR).resolve()
    details: dict[str, dict[str, Any]] = {}
    for filename, expected_sha in CMAPSS_EXPECTED_LF_SHA256.items():
        path = target_dir / filename
        if not path.is_file():
            raise CmapssDatasetError(
                f"NASA C-MAPSS file '{filename}' missing at '{path}'."
            )
        actual_sha = compute_canonical_lf_sha256(path)
        if verify_checksums and actual_sha != expected_sha:
            raise CmapssDatasetError(
                f"Checksum mismatch for '{filename}': expected {expected_sha}, found {actual_sha}."
            )
        details[filename] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": actual_sha,
            "checksum_verified": actual_sha == expected_sha,
        }
    return details


def _read_cmapss_table(file_path: Path) -> pd.DataFrame:
    """Parse 26-column space-delimited C-MAPSS text table safely."""
    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=list(CMAPSS_COLUMNS),
    )
    if df.shape[1] != 26 or df.empty:
        raise CmapssDatasetError(
            f"Unexpected C-MAPSS table shape {df.shape} in '{file_path.name}'."
        )
    if df.isna().any().any():
        raise CmapssDatasetError(
            f"Unexpected missing/non-numeric entries in '{file_path.name}'."
        )
    df["unit_id"] = pd.to_numeric(df["unit_id"], errors="raise").astype(int)
    df["cycle"] = pd.to_numeric(df["cycle"], errors="raise").astype(int)
    df = df.sort_values(["unit_id", "cycle"], ascending=[True, True]).reset_index(drop=True)
    return df


def load_cmapss_fd001(
    data_dir: Path | None = None,
    *,
    rul_cap: int = 125,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    """Load verified FD001 train/test trajectories and ground-truth RUL vector cleanly."""
    if rul_cap < 20:
        raise CmapssDatasetError("rul_cap must be at least 20 cycles.")

    target_dir = (data_dir or CMAPSS_DIR).resolve()
    file_details = verify_cmapss_fd001_files(
        target_dir, verify_checksums=verify_checksums
    )

    train_df = _read_cmapss_table(Path(file_details["train_FD001.txt"]["path"]))
    test_df = _read_cmapss_table(Path(file_details["test_FD001.txt"]["path"]))
    rul_raw_df = pd.read_csv(
        Path(file_details["RUL_FD001.txt"]["path"]),
        sep=r"\s+",
        header=None,
        names=["true_last_rul"],
    )

    test_units = sorted(test_df["unit_id"].unique().tolist())
    if len(rul_raw_df) != len(test_units):
        raise CmapssDatasetError(
            f"RUL_FD001 count ({len(rul_raw_df)}) does not match test unit count ({len(test_units)})."
        )

    # Compute piecewise-capped RUL target strictly per training engine unit
    train_max_cycle = train_df.groupby("unit_id")["cycle"].transform("max")
    train_df["rul_raw"] = train_max_cycle - train_df["cycle"]
    train_df["rul"] = train_df["rul_raw"].clip(upper=rul_cap).astype(float)

    # Map RUL_FD001.txt cleanly to sorted test unit_id (1..100) for post-hoc evaluation only
    rul_map = {
        unit_id: int(val)
        for unit_id, val in zip(test_units, rul_raw_df["true_last_rul"].tolist(), strict=True)
    }
    test_max_cycle = test_df.groupby("unit_id")["cycle"].transform("max")
    test_last_rul_series = test_df["unit_id"].map(rul_map)
    test_df["true_rul_raw"] = test_last_rul_series + (test_max_cycle - test_df["cycle"])
    test_df["true_rul_capped"] = test_df["true_rul_raw"].clip(upper=rul_cap).astype(float)

    return {
        "train_df": train_df,
        "test_df": test_df,
        "test_unit_rul": rul_map,
        "rul_cap": rul_cap,
        "provenance": {
            **CMAPSS_PROVENANCE_META,
            "files": file_details,
            "train_units": int(train_df["unit_id"].nunique()),
            "train_rows": len(train_df),
            "test_units": int(test_df["unit_id"].nunique()),
            "test_rows": len(test_df),
            "rul_cap": rul_cap,
        },
    }
