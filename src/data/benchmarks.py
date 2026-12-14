"""Verified public industrial benchmark dataset loader (AI4I 2020, UCI ID 601)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import BASE_DIR

AI4I_DATASET_PATH: Path = BASE_DIR / "data" / "benchmarks" / "ai4i2020.csv"
AI4I_RAW_UCI_CRLF_SHA256: str = (
    "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
)
AI4I_EXPECTED_SHA256: str = (
    "59db4f1d9c34c58136d89e5a006ec190dcea19e9dbea74f6b3b0c6f22a44d183"
)
AI4I_SOURCE_LABEL: str = "public_benchmark_ai4i"
AI4I_MACHINE_ID: str = "AI4I-BENCHMARK"

AI4I_RAW_COLUMNS: tuple[str, ...] = (
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
)

AI4I_FAILURE_MODE_COLS: tuple[str, ...] = ("HDF", "PWF", "OSF", "TWF", "RNF")

AI4I_FEATURE_COLUMNS: tuple[str, ...] = (
    "type_code",
    "air_temp_c",
    "process_temp_c",
    "temp_diff_c",
    "rotational_speed_rpm",
    "torque_nm",
    "mechanical_power_w",
    "tool_wear_min",
)

AI4I_PROVENANCE_META: dict[str, Any] = {
    "source_key": AI4I_SOURCE_LABEL,
    "dataset_name": "AI4I 2020 Predictive Maintenance Dataset",
    "uci_id": 601,
    "doi": "https://doi.org/10.24432/C5HS5C",
    "source_url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv",
    "license": "CC BY 4.0",
    "author": "Stephan Matzka (HTW Berlin, 2020)",
    "expected_sha256": AI4I_EXPECTED_SHA256,
    "expected_rows": 10000,
    "is_public_benchmark": True,
    "is_synthetic_demo": False,
    "limitation_note": (
        "Published synthetic industrial milling benchmark modeled after physical milling "
        "relationships (CC BY 4.0). Indexed sequentially by UDI without real wall-clock "
        "timestamps; distinct from both this app's internal synthetic_demo generator and "
        "user-uploaded real plant CSVs."
    ),
}


class BenchmarkDatasetError(ValueError):
    """Raised when a public benchmark file is missing, tampered, or malformed."""


def compute_file_sha256(file_path: Path) -> str:
    """Compute canonical LF-normalized SHA-256 digest so line-ending checkouts match across OS."""
    raw = file_path.read_bytes()
    canonical = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(canonical).hexdigest()


def verify_ai4i_dataset_file(
    dataset_path: Path | None = None,
    *,
    expected_sha256: str | None = AI4I_EXPECTED_SHA256,
) -> dict[str, Any]:
    """Verify local AI4I 2020 CSV presence and optional SHA-256 digest."""
    target = (dataset_path or AI4I_DATASET_PATH).resolve()
    if not target.is_file():
        raise BenchmarkDatasetError(
            f"Verified AI4I 2020 dataset file not found at '{target}'. "
            "Run Phase 1 dataset verification or restore data/benchmarks/ai4i2020.csv."
        )
    actual_sha256 = compute_file_sha256(target)
    checksum_verified = expected_sha256 is None or actual_sha256 == expected_sha256
    if not checksum_verified:
        raise BenchmarkDatasetError(
            f"AI4I 2020 checksum mismatch for '{target}': "
            f"expected {expected_sha256}, found {actual_sha256}."
        )
    return {
        "path": str(target),
        "size_bytes": target.stat().st_size,
        "sha256": actual_sha256,
        "checksum_verified": checksum_verified,
    }


def summarize_ai4i_dataset(
    dataset_path: Path | None = None,
    *,
    expected_sha256: str | None = AI4I_EXPECTED_SHA256,
) -> dict[str, Any]:
    """Verify AI4I 2020 file integrity and count rows/failures without full feature engineering."""
    file_info = verify_ai4i_dataset_file(dataset_path, expected_sha256=expected_sha256)
    target = Path(file_info["path"])
    raw = pd.read_csv(target, usecols=["UDI", "Machine failure"])
    if raw.empty:
        raise BenchmarkDatasetError("AI4I 2020 CSV is empty.")
    failure_count = int(pd.to_numeric(raw["Machine failure"], errors="raise").sum())
    return {
        **AI4I_PROVENANCE_META,
        **file_info,
        "row_count": len(raw),
        "failure_count": failure_count,
        "failure_rate_pct": round(100.0 * failure_count / len(raw), 2),
    }


def _derive_ai4i_failure_mode(row: pd.Series) -> str:
    """Map UCI Machine failure + 5 mode flags cleanly without mutating label semantics."""
    if int(row["Machine failure"]) == 0:
        return "normal"
    active = [col for col in AI4I_FAILURE_MODE_COLS if int(row[col]) == 1]
    if len(active) == 1:
        return active[0]
    if len(active) > 1:
        return "multi_mode"
    return "unspecified_failure"


def load_ai4i2020_benchmark(
    dataset_path: Path | None = None,
    *,
    expected_sha256: str | None = AI4I_EXPECTED_SHA256,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, verify, and engineer physical milling features from AI4I 2020 CSV."""
    file_info = verify_ai4i_dataset_file(
        dataset_path, expected_sha256=expected_sha256
    )
    target = Path(file_info["path"])
    raw = pd.read_csv(target)

    missing_cols = [c for c in AI4I_RAW_COLUMNS if c not in raw.columns]
    if missing_cols:
        raise BenchmarkDatasetError(
            f"AI4I 2020 CSV is missing expected columns: {', '.join(missing_cols)}"
        )
    if raw.empty:
        raise BenchmarkDatasetError("AI4I 2020 CSV is empty.")

    df = raw.copy()
    df["UDI"] = pd.to_numeric(df["UDI"], errors="raise").astype(int)
    if df["UDI"].duplicated().any():
        raise BenchmarkDatasetError("AI4I 2020 CSV contains duplicate UDI values.")
    df = df.sort_values("UDI", ascending=True).reset_index(drop=True)

    type_map = {"L": 0.0, "M": 1.0, "H": 2.0}
    unknown_types = sorted(set(df["Type"].astype(str).unique()) - set(type_map))
    if unknown_types:
        raise BenchmarkDatasetError(
            f"Unexpected AI4I Type values: {', '.join(unknown_types)}"
        )

    air_temp_c = pd.to_numeric(df["Air temperature [K]"], errors="coerce") - 273.15
    process_temp_c = pd.to_numeric(df["Process temperature [K]"], errors="coerce") - 273.15
    rpm = pd.to_numeric(df["Rotational speed [rpm]"], errors="coerce")
    torque = pd.to_numeric(df["Torque [Nm]"], errors="coerce")
    tool_wear = pd.to_numeric(df["Tool wear [min]"], errors="coerce")

    out = pd.DataFrame(
        {
            "udi": df["UDI"],
            "product_id": df["Product ID"].astype(str),
            "machine_type_tier": df["Type"].astype(str),
            "machine_id": AI4I_MACHINE_ID,
            # Deterministic sequential index mapped to UTC 1-min steps for split ordering only
            "timestamp": pd.Timestamp("2020-01-01T00:00:00Z")
            + pd.to_timedelta(df["UDI"] - 1, unit="min"),
            "type_code": df["Type"].map(type_map).astype(float),
            "air_temp_c": np.round(air_temp_c.astype(float), 4),
            "process_temp_c": np.round(process_temp_c.astype(float), 4),
            "temp_diff_c": np.round((process_temp_c - air_temp_c).astype(float), 4),
            "rotational_speed_rpm": rpm.astype(float),
            "torque_nm": np.round(torque.astype(float), 4),
            "mechanical_power_w": np.round(
                (torque * rpm * 2.0 * math.pi / 60.0).astype(float), 4
            ),
            "tool_wear_min": tool_wear.astype(float),
            "binary_failure": pd.to_numeric(df["Machine failure"], errors="raise").astype(int),
        }
    )
    out["binary_label"] = np.where(out["binary_failure"] == 1, "failure", "normal")
    out["failure_mode_label"] = df.apply(_derive_ai4i_failure_mode, axis=1)
    for mode_col in AI4I_FAILURE_MODE_COLS:
        out[mode_col] = pd.to_numeric(df[mode_col], errors="raise").astype(int)

    provenance = {
        **AI4I_PROVENANCE_META,
        **file_info,
        "row_count": len(out),
        "failure_count": int(out["binary_failure"].sum()),
        "failure_rate_pct": round(100.0 * float(out["binary_failure"].mean()), 2),
        "failure_mode_counts": {
            str(k): int(v) for k, v in out["failure_mode_label"].value_counts().items()
        },
        "timeline_note": (
            "Synthetic 1-minute UTC index derived sequentially from UDI ordering; "
            "AI4I 2020 contains UDI order rather than plant wall-clock timestamps."
        ),
    }
    return out, provenance
