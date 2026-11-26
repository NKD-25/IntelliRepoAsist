"""Tests for ML feature extraction and commit labelling."""

from app.diff_parser import FileChange, Hunk, parse_diff
from app.ml.features import FEATURE_NAMES, extract_features
from app.ml.train import label_commit
from app.schemas import Issue, Metrics


def _make_change(lines_added: int = 10) -> FileChange:
    hunk = Hunk(old_start=1, old_count=0, new_start=1, new_count=lines_added)
    hunk.new_lines = ["+def f():"] + ["+    pass"] * (lines_added - 1)
    hunk.old_lines = list(hunk.new_lines)
    return FileChange(
        old_path="app/x.py",
        new_path="app/x.py",
        is_new_file=True,
        hunks=[hunk],
    )


FIX_DIFF = """diff --git a/pkg/io/reader.py b/pkg/io/reader.py
--- a/pkg/io/reader.py
+++ b/pkg/io/reader.py
@@ -10,4 +10,9 @@ def read(path):
     data = load(path)
-    return data.value
+    # guard against missing payloads
+    if data is None:
+        raise ValueError("empty payload")
+    try:
+        return data.value
+    except AttributeError:
+        return None
"""


def test_extract_features_has_expected_keys() -> None:
    fc = _make_change()
    issues = [
        Issue(type="sql_injection", severity="high", line=3, message="m", suggestion="s")
    ]
    feats = extract_features(fc, issues, Metrics(), files_in_change=3)

    assert list(feats.keys()) == FEATURE_NAMES
    assert feats["lines_added"] == 10
    assert feats["is_new_file"] == 1.0
    assert feats["lines_ratio"] == 1.0
    assert feats["files_in_change"] == 3.0
    assert feats["added_def"] == 1.0
    assert feats["risky_api_count"] == 1.0
    assert all(isinstance(v, float) for v in feats.values())


def test_non_security_issues_do_not_count_as_risky() -> None:
    issues = [Issue(type="pylint_C0114", severity="low", line=1, message="m")]
    feats = extract_features(_make_change(), issues)
    assert feats["risky_api_count"] == 0.0


def test_bug_fix_patterns_are_counted() -> None:
    fc = parse_diff(FIX_DIFF)[0]
    feats = extract_features(fc, [])
    assert feats["lines_added"] == 7.0
    assert feats["lines_deleted"] == 1.0
    assert feats["added_if"] == 1.0
    assert feats["added_none_check"] == 1.0
    assert feats["added_raise"] == 1.0
    assert feats["added_try_except"] == 2.0
    assert feats["added_return"] == 2.0
    assert feats["added_comment"] == 1.0
    assert feats["nesting_depth"] == 2.0
    assert feats["path_depth"] == 2.0
    assert feats["is_test_file"] == 0.0


def test_test_file_detection() -> None:
    diff = FIX_DIFF.replace("pkg/io/reader.py", "tests/test_reader.py")
    feats = extract_features(parse_diff(diff)[0], [])
    assert feats["is_test_file"] == 1.0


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
    fc = parse_diff(diff)[0]
    feats = extract_features(fc, [], Metrics(), history=None)
    assert feats["lines_added"] == 3.0
    assert feats["lines_deleted"] == 1.0
    assert feats["added_import"] == 1.0
    assert 0.0 < feats["lines_ratio"] <= 1.0


def test_label_commit_rules() -> None:
    assert label_commit("Fix crash when config file is missing (#123)") == 1
    assert label_commit("BUG: read_csv drops last row") == 1
    assert label_commit("\U0001F41B Fix sponsors auth") == 1
    assert label_commit("Add support for pathlib.Path") == 0
    assert label_commit("Fixed #37278 -- Made QuerySet understand aliases.") == 0
    assert label_commit("Fixed #1 -- Fixed crash in admin on empty list.") == 1
    assert label_commit("Fix typo in README") is None
    assert label_commit("DOC: fix docstring") is None
    assert label_commit('Revert "Fix crash"') is None
    assert label_commit("") is None
