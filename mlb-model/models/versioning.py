"""
models/versioning.py
Model artifact versioning: save, load, and list model versions.
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import sys
from datetime import datetime
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

# Artifacts directory relative to this file's parent (models/)
_MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
_ARTIFACTS_DIR = os.path.join(_MODELS_DIR, "artifacts")


def _ensure_artifacts_dir() -> str:
    """Create the artifacts directory if it does not exist. Returns its path."""
    os.makedirs(_ARTIFACTS_DIR, exist_ok=True)
    return _ARTIFACTS_DIR


def save_model(
    model: Any,
    model_type: str,
    metadata: dict | None = None,
) -> str:
    """
    Save a model to models/artifacts/{model_type}_{timestamp}.pkl with
    an accompanying JSON metadata file.

    Parameters
    ----------
    model      : Any   The model object to serialise (must be picklable)
    model_type : str   Logical model name, e.g. 'logistic', 'xgb', 'poisson'
    metadata   : dict  Optional dict with extra info (metrics, feature_cols, etc.)

    Returns
    -------
    str – absolute path to the saved .pkl file

    Raises
    ------
    ValueError if model_type is empty
    OSError   if the file cannot be written
    """
    if not model_type:
        raise ValueError("model_type must be a non-empty string.")

    _ensure_artifacts_dir()

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    base_name = f"{model_type}_{timestamp}"
    pkl_path = os.path.join(_ARTIFACTS_DIR, f"{base_name}.pkl")
    meta_path = os.path.join(_ARTIFACTS_DIR, f"{base_name}.json")

    # Save model pickle
    with open(pkl_path, "wb") as fh:
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Model saved: %s", pkl_path)

    # Build and save metadata
    meta = {
        "model_type": model_type,
        "timestamp": timestamp,
        "saved_at_utc": datetime.utcnow().isoformat(),
        "pkl_path": pkl_path,
    }
    if metadata:
        meta.update(metadata)

    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=str)
    logger.info("Metadata saved: %s", meta_path)

    return pkl_path


def load_model(model_type: str, version: str = "latest") -> Any:
    """
    Load a model from models/artifacts/.

    Parameters
    ----------
    model_type : str  Logical model name (e.g. 'xgb')
    version    : str  'latest' to load the most recently saved version,
                      or a specific timestamp string like '20250101_120000'

    Returns
    -------
    The unpickled model object.

    Raises
    ------
    FileNotFoundError if no matching artifacts are found
    ValueError        if version string is invalid
    """
    _ensure_artifacts_dir()
    versions = list_versions(model_type)

    if not versions:
        raise FileNotFoundError(
            f"No saved artifacts found for model_type='{model_type}' "
            f"in {_ARTIFACTS_DIR}."
        )

    if version == "latest":
        pkl_path = versions[-1]["pkl_path"]
    else:
        matched = [v for v in versions if v["timestamp"] == version]
        if not matched:
            available = [v["timestamp"] for v in versions]
            raise ValueError(
                f"Version '{version}' not found for model_type='{model_type}'. "
                f"Available timestamps: {available}"
            )
        pkl_path = matched[0]["pkl_path"]

    logger.info("Loading model from: %s", pkl_path)
    with open(pkl_path, "rb") as fh:
        model = pickle.load(fh)
    return model


def list_versions(model_type: str) -> list[dict]:
    """
    List all saved versions for a given model type, sorted by timestamp ascending.

    Parameters
    ----------
    model_type : str  Logical model name

    Returns
    -------
    list of dicts, each with:
        timestamp  : str   e.g. '20250101_120000'
        pkl_path   : str   Absolute path to the .pkl file
        meta_path  : str   Absolute path to the .json metadata file (may not exist)
        metadata   : dict  Parsed metadata (empty if JSON missing)
    """
    _ensure_artifacts_dir()

    prefix = f"{model_type}_"
    entries = []

    for fname in os.listdir(_ARTIFACTS_DIR):
        if not fname.startswith(prefix) or not fname.endswith(".pkl"):
            continue

        stem = fname[: -len(".pkl")]  # e.g. 'xgb_20250101_120000'
        # Extract timestamp: everything after the model_type prefix
        timestamp = stem[len(prefix):]

        pkl_path = os.path.join(_ARTIFACTS_DIR, fname)
        meta_path = os.path.join(_ARTIFACTS_DIR, f"{stem}.json")

        meta: dict = {}
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
            except Exception as exc:
                logger.warning("Could not read metadata %s: %s", meta_path, exc)

        entries.append(
            {
                "timestamp": timestamp,
                "pkl_path": pkl_path,
                "meta_path": meta_path,
                "metadata": meta,
            }
        )

    # Sort by timestamp string (YYYYMMDD_HHMMSS is lexicographically sortable)
    entries.sort(key=lambda e: e["timestamp"])
    return entries
