import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .paths import METADATA_PATH, METRICS_PATH, MODEL_PATH, REFERENCE_PROFILE_PATH, THRESHOLD_PATH

_model = None
_threshold = None
_metrics = None
_metadata = None
_reference_profile = None

FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "contract_type",
    "internet_service",
    "tech_support",
    "online_security",
]


def load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run `python -m app.train` first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_proba(features: list[float]) -> float:
    model = load_model()
    x = pd.DataFrame([np.array(features, dtype=float)], columns=FEATURE_COLUMNS)
    proba = model.predict_proba(x)[0, 1]
    return float(proba)


def load_threshold() -> float:
    global _threshold
    if _threshold is None:
        if not THRESHOLD_PATH.exists():
            _threshold = 0.5
            return _threshold

        raw = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
        _threshold = float(raw.get("threshold", 0.5))
    return _threshold


def predict_label(proba: float) -> int:
    threshold = load_threshold()
    return int(proba >= threshold)


def get_metrics() -> dict[str, Any]:
    global _metrics
    if _metrics is None:
        if not METRICS_PATH.exists():
            return {"error": f"Metrics not found at {METRICS_PATH}. Run `python -m app.train`."}
        _metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return _metrics


def get_metadata() -> dict[str, Any]:
    global _metadata
    if _metadata is None:
        if not METADATA_PATH.exists():
            return {"error": f"Metadata not found at {METADATA_PATH}. Run `python -m app.train`."}
        _metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return _metadata


def get_reference_profile() -> dict[str, Any]:
    global _reference_profile
    if _reference_profile is None:
        if not REFERENCE_PROFILE_PATH.exists():
            return {
                "error": f"Reference profile not found at {REFERENCE_PROFILE_PATH}. Run `python -m app.train`."
            }
        _reference_profile = json.loads(REFERENCE_PROFILE_PATH.read_text(encoding="utf-8"))
    return _reference_profile
