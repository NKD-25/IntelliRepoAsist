"""Tests for the model interface and heuristic fallback."""

import pytest

from app.ml import model as model_api
from app.ml.features import extract_features
from app.schemas import Metrics
from app.diff_parser import FileChange, Hunk


@pytest.fixture(autouse=True)
def reset_model():
    model_api.reset_model_for_tests()
    yield
    model_api.reset_model_for_tests()


def _base_features() -> dict:
    hunk = Hunk(old_start=1, old_count=0, new_start=1, new_count=3)
    hunk.new_lines = ["+def f():", "+    return 1", "+    return 2"]
    hunk.old_lines = list(hunk.new_lines)
    fc = FileChange(old_path="a.py", new_path="a.py", hunks=[hunk])
    metrics = Metrics(cyclomatic_complexity=5, sloc=5, risky_api_count=1)
    return extract_features(fc, [], metrics)


def test_heuristic_output_is_probability() -> None:
    feats = _base_features()
    score = model_api.heuristic_bug_proneness(feats)
    assert 0.0 <= score <= 1.0
    assert isinstance(score, float)


def test_model_version_without_artifacts(monkeypatch, tmp_path) -> None:
    # Point the artifact search at an empty dir so this is deterministic
    # even when a trained model.joblib exists in the real artifacts folder.
    monkeypatch.setattr(model_api.settings, "MODEL_DIR", str(tmp_path))
    model_api.reset_model_for_tests()
    assert model_api.model_version() == "v1.0-heuristic"
    assert model_api.model_info()["model_loaded"] is False


def test_predict_returns_float_in_unit_interval() -> None:
    feats = _base_features()
    score = model_api.predict_bug_proneness(feats)
    assert 0.0 <= score <= 1.0


def test_heuristic_sensitivity() -> None:
    low = _base_features()
    high = dict(low)
    high["risky_api_count"] = 8
    high["cyclomatic_complexity"] = 60
    high["lines_added"] = 500
    assert model_api.heuristic_bug_proneness(high) > model_api.heuristic_bug_proneness(low)


def test_predict_with_mocked_model(monkeypatch) -> None:
    """Simulate a loaded classifier and verify we call predict_proba."""
    feats = _base_features()

    class FakeModel:
        def predict_proba(self, X):
            return [[0.3, 0.7]]

    monkeypatch.setattr(model_api, "_model", FakeModel())
    monkeypatch.setattr(model_api, "_feature_config", {"feature_names": None})
    monkeypatch.setattr(model_api, "_model_version", "v1.0-trained")

    score = model_api.predict_bug_proneness(feats)
    assert score == pytest.approx(0.7)