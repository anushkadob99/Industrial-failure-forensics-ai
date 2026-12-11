"""Unit tests for centralized application configuration."""

from __future__ import annotations

from pathlib import Path

from src import __version__, config


def test_package_version_defined() -> None:
    """Package exposes a semantic version string."""
    assert isinstance(__version__, str)
    assert len(__version__.split(".")) == 3


def test_base_dir_resolves_dynamically() -> None:
    """Paths resolve dynamically relative to repository root."""
    assert config.BASE_DIR.exists()
    assert config.DATA_DIR == config.BASE_DIR / "data"
    assert config.DOCS_DIR == config.BASE_DIR / "docs"
    assert config.DEFAULT_DB_PATH == config.DATA_DIR / "forensics.db"


def test_get_database_url_default_and_override(
    monkeypatch, tmp_path: Path
) -> None:
    """Default uses portable SQLite URL; DATABASE_URL env overrides it."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    custom_db = tmp_path / "test.db"
    assert config.get_database_url(custom_db) == f"sqlite:///{custom_db.as_posix()}"

    monkeypatch.setenv("DATABASE_URL", "sqlite:///memory_override.db")
    assert config.get_database_url() == "sqlite:///memory_override.db"


def test_constants_and_illustrative_ranges() -> None:
    """Freshness thresholds, sensor specs, and ML defaults are valid."""
    assert config.LIVE_MAX_AGE_MINUTES > 0
    assert config.RECENT_MAX_AGE_HOURS >= 1
    assert 0.0 < config.CLASSIFIER_UNCERTAIN_THRESHOLD < 1.0
    assert set(config.SENSOR_COLUMNS) == set(config.ILLUSTRATIVE_SENSOR_RANGES.keys())
    for spec in config.ILLUSTRATIVE_SENSOR_RANGES.values():
        assert spec.plausible_min < spec.plausible_max
        assert spec.unit


def test_ensure_runtime_directories(tmp_path: Path) -> None:
    """Runtime directory helper creates expected folders inside base_dir."""
    created = config.ensure_runtime_directories(tmp_path)
    assert set(created.keys()) == {"data", "raw", "processed", "models", "reports"}
    for path in created.values():
        assert path.is_dir()
