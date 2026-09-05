"""Tests for ML feature extraction."""

from app.diff_parser import FileChange, Hunk, parse_diff
from app.ml.features import FEATURE_NAMES, extract_features
from app.schemas import Issue, Metrics


def _make_change(lines_added: int = 10) -> FileChange:
    hunk = Hunk(old_start=1, old_count=0, new_start=1, new_count=lines_added)
    hunk.new_lines = ["+def f():"] + ["+    pass"] * (lines_added - 1)
    hunk.old_lines = ["+def f():"] + ["+    pass"] * (lines_added - 1)
    return FileChange(
        old_path="app/x.py",
        new_path="app/x.py",
        is_new_file=True,
        hunks=[hunk],
    )


def test_extract_features_has_expected_keys() -> None:
    fc = _make_change()
    issues = [
        Issue(
            type="sql_injection",
            severity="high",
            line=3,
            message="m",
            suggestion="s",
        )
    ]
    metrics = Metrics(
        sloc=50,
        cyclomatic_complexity=8,
        num_imports=4,
        num_functions=3,
        num_classes=1,
        nesting_depth=2,
        risky_api_count=1,
    )
    history = {
        "churn_30d": 12,
        "churn_90d": 30,
        "num_authors_30d": 2,
        "bug_count_6m": 1,
    }
    feats = extract_features(fc, issues, metrics, history=history)

    assert list(feats.keys()) == FEATURE_NAMES
    assert feats["lines_added"] == 10
    assert feats["is_new_file"] == 1.0
    assert feats["cyclomatic_complexity"] == 8.0
    assert feats["has_sql_injection"] == 1.0
    assert feats["churn_30d"] == 12.0
    assert feats["lines_ratio"] == 1.0


def test_extract_features_defaults_history() -> None:
    fc = _make_change(lines_added=5)
    feats = extract_features(fc, [], Metrics(), history=None)
    assert feats["churn_30d"] == 0.0
    assert feats["churn_90d"] == 0.0
    assert feats["num_authors_30d"] == 0.0
    assert feats["bug_count_6m"] == 0.0


def test_features_from_parsed_diff() -> None:
    diff = """diff --git a/app/x.py b/app/x.py
--- a/app/x.py
+++ b/app/x.py
@@ -1,2 +1,3 @@
-import old
+import new
+def f():
+    return 1
"""
    files = parse_diff(diff)
    assert files
    fc = files[0]
    feats = extract_features(fc, [], Metrics(), history=None)
    assert feats["lines_added"] == 3.0
    assert feats["lines_deleted"] == 1.0
    assert 0.0 < feats["lines_ratio"] <= 1.0