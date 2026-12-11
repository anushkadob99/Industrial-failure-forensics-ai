"""Model artifact persistence helpers using joblib."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.config import MODELS_DIR


def save_model_artifact(
    artifact: Any,
    filename: str,
    *,
    models_dir: Path | None = None,
) -> Path:
    """Serialize a trained model/pipeline bundle cleanly under models_dir."""
    target_dir = (models_dir or MODELS_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename
    joblib.dump(artifact, target_path)
    return target_path


def load_model_artifact(path: str | Path) -> Any:
    """Load a previously serialized model/pipeline bundle."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Model artifact not found: {target}")
    return joblib.load(target)
