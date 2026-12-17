"""Centralized configuration for Industrial Failure Forensics AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = BASE_DIR / "models"
REPORTS_DIR: Path = BASE_DIR / "reports"
DOCS_DIR: Path = BASE_DIR / "docs"
DEFAULT_DB_PATH: Path = DATA_DIR / "forensics.db"

APP_TITLE: str = "Industrial Failure Forensics AI"
PROTOTYPE_DISCLAIMER: str = (
    "Educational prototype for post-event failure investigation. "
    "Uses synthetic demo data unless permissioned industrial logs are supplied. "
    "Not certified for safety-critical maintenance decisions."
)

# Data freshness thresholds (never label historical/stale logs as LIVE)
LIVE_MAX_AGE_MINUTES: int = 15
RECENT_MAX_AGE_HOURS: int = 24

# Minimum CSV / sensor contract constants
REQUIRED_CSV_COLUMNS: tuple[str, ...] = ("timestamp", "machine_id")
SENSOR_COLUMNS: tuple[str, ...] = (
    "temperature",
    "vibration",
    "voltage",
    "current",
    "rpm",
    "load",
)
FAULT_CLASSES: tuple[str, ...] = (
    "normal",
    "overheating",
    "abnormal_vibration",
    "voltage_instability",
)
CLASSIFIER_UNCERTAIN_THRESHOLD: float = 0.60
DEFAULT_RANDOM_SEED: int = 42


@dataclass(frozen=True)
class SensorSpec:
    """Illustrative unit and plausible/warning bounds for a sensor channel."""

    unit: str
    plausible_min: float
    plausible_max: float
    warn_low: float | None
    warn_high: float | None


# Illustrative prototype ranges only — NOT universal industrial standards.
ILLUSTRATIVE_SENSOR_RANGES: dict[str, SensorSpec] = {
    "temperature": SensorSpec("°C", -40.0, 250.0, None, 85.0),
    "vibration": SensorSpec("mm/s RMS", 0.0, 50.0, None, 4.5),
    "voltage": SensorSpec("V", 0.0, 1000.0, 207.0, 253.0),
    "current": SensorSpec("A", 0.0, 500.0, None, 18.0),
    "rpm": SensorSpec("rev/min", 0.0, 10000.0, 1200.0, 1650.0),
    "load": SensorSpec("%", 0.0, 150.0, None, 95.0),
}


def normalize_database_url(raw_url: str) -> str:
    """Normalize PostgreSQL URLs to use installed psycopg v3 SQLAlchemy driver."""
    clean = raw_url.strip()
    if clean.startswith("postgres://"):
        return "postgresql+psycopg://" + clean[len("postgres://") :]
    if clean.startswith("postgresql://"):
        return "postgresql+psycopg://" + clean[len("postgresql://") :]
    return clean


def get_database_url(db_path: Path | None = None) -> str:
    """Return DATABASE_URL from env/secrets or a portable local SQLite URL."""
    env_url = os.getenv("DATABASE_URL")
    if env_url and env_url.strip():
        return normalize_database_url(env_url)
    if db_path is None:
        try:
            import streamlit as st

            sec_db = st.secrets.get("database", {}) if hasattr(st, "secrets") else {}
            sec_url = (
                sec_db.get("url")
                if isinstance(sec_db, dict)
                else st.secrets.get("DATABASE_URL")
            )
            if isinstance(sec_url, str) and sec_url.strip():
                return normalize_database_url(sec_url)
        except Exception:  # noqa: BLE001 - Streamlit secrets unavailable outside app runtime
            sec_url = None
    target = (db_path or DEFAULT_DB_PATH).resolve()
    return f"sqlite:///{target.as_posix()}"


def ensure_runtime_directories(base_dir: Path | None = None) -> dict[str, Path]:
    """Create local runtime folders if absent and return their paths."""
    root = (base_dir or BASE_DIR).resolve()
    dirs = {
        "data": root / "data",
        "raw": root / "data" / "raw",
        "processed": root / "data" / "processed",
        "models": root / "models",
        "reports": root / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs
