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
    if not filename or not filename.strip():
        raise ValueError("Model artifact filename must not be empty.")
    if "/" in filename or "\\" in filename or filename in {".", ".."} or Path(filename).name != filename:
        raise ValueError(
            f"Invalid model artifact filename '{filename}': path separators or traversal are not allowed."
        )
    target_dir = (models_dir or MODELS_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = (target_dir / filename).resolve()
    if target_path.parent != target_dir:
        raise ValueError(
            f"Invalid model artifact filename '{filename}': resolves outside target directory."
        )
    joblib.dump(artifact, target_path)
    return target_path


def load_model_artifact(path: str | Path) -> Any:
    """Load a previously serialized model/pipeline bundle."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Model artifact not found: {target}")
    return joblib.load(target)
