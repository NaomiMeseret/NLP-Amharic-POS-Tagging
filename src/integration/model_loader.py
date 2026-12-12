from pathlib import Path
from typing import Any

from src.hmm.model_io import load_model as _load_hmm_model


def load_trained_model(model_dir: str | Path = "outputs/model") -> Any:
    """Load the saved HMM model from disk without retraining."""
    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Model directory not found: {model_path}")

    for required in (model_path / "model.npz", model_path / "model_meta.json"):
        if not required.exists():
            raise FileNotFoundError(f"Missing required model file: {required}")

    return _load_hmm_model(model_path)