"""Bug-proneness prediction model.

Loads ``model.joblib`` from the artifacts directory on first use (lazy, so
CLI/tests without a trained model still work). When no model exists we fall
back to a small, deterministic heuristic:

    bug_proneness = sigmoid(0.4*risky_api_count
                            + 0.3*(cyclomatic_complexity/10)
                            + 0.3*(lines_added/50))

The heuristic is deliberately documented and inspectable; it is replaced by
the trained RandomForestClassifier once ``python -m app.ml.train`` runs.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from app.config import settings
from app.ml.features import FEATURE_NAMES, feature_vector

logger = logging.getLogger(__name__)

_MODEL_VERSION_TRAINED = "v2.0-random-forest"
_DEFAULT_THRESHOLD = 0.5
_MODEL_VERSION_HEURISTIC = "v1.0-heuristic"

_model = None
_feature_config: dict | None = None
_model_version = _MODEL_VERSION_HEURISTIC


def _load_model() -> None:
    """Load model.joblib + feature_config.json once. Idempotent."""
    global _model, _feature_config, _model_version
    if _model is not None or _feature_config is not None:
        return

    model_path = settings.model_dir / "model.joblib"
    config_path = settings.model_dir / "feature_config.json"

    if not (model_path.exists() and config_path.exists()):
        logger.info(
            "No model artifacts found at %s; using heuristic fallback.",
            settings.model_dir,
        )
        _model_version = _MODEL_VERSION_HEURISTIC
        return

    try:
        import joblib

        _model = joblib.load(str(model_path))
        with open(config_path, "r", encoding="utf-8") as fh:
            _feature_config = json.load(fh)
        expected = _feature_config.get("feature_names")
        if expected and expected != FEATURE_NAMES:
            logger.warning(
                "Feature config mismatch (model:%s vs code:%s); "
                "sticking with heuristic to avoid garbage predictions.",
                len(expected),
                len(FEATURE_NAMES),
            )
            _model = None
            _feature_config = None
            _model_version = _MODEL_VERSION_HEURISTIC
            return
        _model_version = _feature_config.get("model_version", _MODEL_VERSION_TRAINED)
        logger.info("Loaded trained model version %s", _model_version)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Failed to load model: %s", exc)
        _model = None
        _feature_config = None
        _model_version = _MODEL_VERSION_HEURISTIC


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def heuristic_bug_proneness(features: dict[str, float]) -> float:
    """Deterministic heuristic score in [0, 1].

    Heuristic formula (documented in module docstring):

        sigmoid(0.4 * risky_api_count
                + 0.3 * (cyclomatic_complexity / 10)
                + 0.3 * (lines_added / 50))
    """
    risky_api_count = float(features.get("risky_api_count", 0.0))
    complexity = float(features.get("cyclomatic_complexity", 0.0))
    lines_added = float(features.get("lines_added", 0.0))

    value = (
        0.4 * risky_api_count
        + 0.3 * (complexity / 10.0)
        + 0.3 * (lines_added / 50.0)
    )
    return round(_sigmoid(value), 4)


def predict_bug_proneness(features: dict[str, float]) -> float:
    """Return the probability in [0, 1] that the file introduces a bug.

    Uses the trained model when available, otherwise the heuristic fallback.
    """
    _load_model()
    if _model is not None:
        try:
            import pandas as pd

            # Named columns match the DataFrame the forest was fitted on.
            vector = pd.DataFrame([feature_vector(features)], columns=FEATURE_NAMES)
            # Model might be a classifier (predict_proba) or a regression.
            proba = getattr(_model, "predict_proba", None)
            if proba is not None:
                predicted = proba(vector)[0]
                # Binary classifier -> probability of positive class.
                if len(predicted) > 1:
                    return round(float(predicted[1]), 4)
                return round(float(predicted[0]), 4)
            # Regressor path.
            pred = _model.predict(vector)[0]
            return round(max(0.0, min(1.0, float(pred))), 4)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Prediction failed (%s); using heuristic.", exc)
    return heuristic_bug_proneness(features)


def decision_threshold() -> float:
    """Probability above which a file is flagged as likely buggy."""
    _load_model()
    if _feature_config and _model is not None:
        return float(_feature_config.get("threshold", _DEFAULT_THRESHOLD))
    return _DEFAULT_THRESHOLD


def is_high_risk(probability: float) -> bool:
    """True when ``probability`` crosses the trained decision threshold."""
    return probability >= decision_threshold()


def model_info() -> dict:
    """Return metadata about the loaded model / fallback."""
    _load_model()
    return {
        "model_loaded": _model is not None,
        "model_version": _model_version,
        "artifact_dir": str(settings.model_dir),
        "algorithm": _feature_config.get("algorithm") if _feature_config else None,
        "threshold": decision_threshold(),
        "test_metrics": _feature_config.get("test_metrics") if _feature_config else None,
    }


def model_version() -> str:
    """Return the active model version string."""
    _load_model()
    return _model_version


def reset_model_for_tests() -> None:
    """Test hook: force a re-load of artifacts on next prediction."""
    global _model, _feature_config, _model_version
    _model = None
    _feature_config = None
    _model_version = _MODEL_VERSION_HEURISTIC