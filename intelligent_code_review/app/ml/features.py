"""Feature extraction for the bug-proneness model.

Every changed file is reduced to a fixed-length numeric vector. All
features are computed **from the diff alone** (plus the custom AST
detectors run on the reconstructed new content), so the exact same numbers
are available at training time (historic commits) and at review time
(a live PR diff). Nothing depends on git history or full-file checkouts
that the review service cannot see.

Feature groups
--------------
- **Size**: lines added/deleted, hunks, new-file flag, add ratio, how many
  files the change touches.
- **Path**: test file, ``__init__``, directory depth.
- **Added-line content**: guard clauses, exception handling, ``None``
  checks, comments ... the patterns that bug fixes typically add.
- **Deleted-line content**: what the change removes.
- **Structure**: complexity / nesting / definitions in the changed code.
- **Security**: findings from the custom static-analysis detectors.

The names must match ``artifacts/feature_config.json`` produced by
``app.ml.train`` so a loaded model is applied to identical columns.
"""

from __future__ import annotations

import re
from typing import Any

from app.diff_parser import FileChange
from app.schemas import Issue, Metrics

# Canonical feature order. Training builds its matrix in this order and the
# model is refused at load time if the saved list differs.
FEATURE_NAMES: list[str] = [
    # size
    "lines_added",
    "lines_deleted",
    "hunk_count",
    "is_new_file",
    "lines_ratio",  # added / max(added + deleted, 1)
    "files_in_change",
    # path
    "is_test_file",
    "is_init_file",
    "path_depth",
    # added-line content
    "added_if",
    "added_try_except",
    "added_raise",
    "added_return",
    "added_none_check",
    "added_comment",
    "added_def",
    "added_import",
    # deleted-line content
    "deleted_if",
    "deleted_def",
    "deleted_comment",
    # structure of the changed code
    "cyclomatic_complexity",
    "nesting_depth",
    "num_functions",
    "num_classes",
    # security
    "risky_api_count",
]

# Issue types produced by the custom detectors in app.static_analysis.
SECURITY_ISSUE_TYPES = {
    "sql_injection",
    "unsafe_yaml",
    "dangerous_eval",
    "dangerous_input",
    "dangerous_shell",
    "hardcoded_secret",
    "unsafe_deserialization",
}

_IF_RE = re.compile(r"^\s*(if|elif)\b")
_TRY_RE = re.compile(r"^\s*(try\s*:|except\b|finally\s*:)")
_RAISE_RE = re.compile(r"^\s*raise\b")
_RETURN_RE = re.compile(r"^\s*return\b")
_NONE_RE = re.compile(r"\bis\s+(not\s+)?None\b|[!=]=\s*None\b")
_COMMENT_RE = re.compile(r"^\s*#")
_DEF_RE = re.compile(r"^\s*(async\s+)?def\s")
_IMPORT_RE = re.compile(r"^\s*(import|from)\s+\S+")
_DECISION_RE = re.compile(r"^\s*(if|elif|for|while|except|with)\b|\band\b|\bor\b")
_CLASS_RE = re.compile(r"^\s*class\s")


def _changed_lines(file_change: FileChange) -> tuple[list[str], list[str]]:
    """Return (added, deleted) code lines without their +/- markers."""
    added: list[str] = []
    deleted: list[str] = []
    for hunk in file_change.hunks:
        for line in hunk.new_lines:
            if line.startswith("+") and not line.startswith("+++"):
                added.append(line[1:])
            elif line.startswith("-") and not line.startswith("---"):
                deleted.append(line[1:])
    return added, deleted


def _count(regex: re.Pattern[str], lines: list[str]) -> float:
    return float(sum(1 for ln in lines if regex.search(ln)))


def _is_test_path(path: str) -> bool:
    p = path.replace("\\", "/").lower()
    name = p.rsplit("/", 1)[-1]
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
        or "/tests/" in f"/{p}"
        or "/test/" in f"/{p}"
        or "/testing/" in f"/{p}"
    )


def _lines_ratio(added: int, deleted: int) -> float:
    total = added + deleted
    return added / total if total > 0 else 0.0


def _nesting_depth(lines: list[str]) -> float:
    """Deepest indentation level (4-space units) among changed code lines."""
    depth = 0
    for ln in lines:
        if not ln.strip() or _COMMENT_RE.match(ln):
            continue
        expanded = ln.expandtabs(4)
        indent = len(expanded) - len(expanded.lstrip(" "))
        depth = max(depth, indent // 4)
    return float(depth)


def extract_features(
    file_change: FileChange,
    issues: list[Issue] | None = None,
    metrics: Metrics | None = None,  # kept for API compatibility; unused
    history: dict[str, Any] | None = None,  # kept for API compatibility; unused
    files_in_change: int = 1,
) -> dict[str, float]:
    """Build the canonical feature dict for one changed file.

    Args:
        file_change: Parsed diff entry for the file.
        issues: Static-analysis findings for the file's new content.
        metrics: Ignored. Structure features are derived from the diff
            itself so training and inference agree exactly.
        history: Ignored (history is not observable at review time).
        files_in_change: Number of code files touched by the same commit/PR.

    Returns:
        A dict with exactly ``FEATURE_NAMES`` keys mapped to floats.
    """
    issues = issues or []
    added, deleted = _changed_lines(file_change)
    path = file_change.path or ""
    code_added = [ln for ln in added if ln.strip() and not _COMMENT_RE.match(ln)]

    features: dict[str, float] = {
        "lines_added": float(len(added)),
        "lines_deleted": float(len(deleted)),
        "hunk_count": float(file_change.hunk_count),
        "is_new_file": float(file_change.is_new_file),
        "lines_ratio": _lines_ratio(len(added), len(deleted)),
        "files_in_change": float(max(1, files_in_change)),
        "is_test_file": float(_is_test_path(path)),
        "is_init_file": float(path.endswith("__init__.py")),
        "path_depth": float(path.replace("\\", "/").count("/")),
        "added_if": _count(_IF_RE, added),
        "added_try_except": _count(_TRY_RE, added),
        "added_raise": _count(_RAISE_RE, added),
        "added_return": _count(_RETURN_RE, added),
        "added_none_check": _count(_NONE_RE, added),
        "added_comment": _count(_COMMENT_RE, added),
        "added_def": _count(_DEF_RE, added),
        "added_import": _count(_IMPORT_RE, added),
        "deleted_if": _count(_IF_RE, deleted),
        "deleted_def": _count(_DEF_RE, deleted),
        "deleted_comment": _count(_COMMENT_RE, deleted),
        "cyclomatic_complexity": float(
            sum(len(_DECISION_RE.findall(ln)) for ln in code_added)
        ),
        "nesting_depth": _nesting_depth(added),
        "num_functions": _count(_DEF_RE, added),
        "num_classes": _count(_CLASS_RE, added),
        "risky_api_count": float(
            sum(1 for i in issues if i.type in SECURITY_ISSUE_TYPES)
        ),
    }
    return {name: features[name] for name in FEATURE_NAMES}


def feature_vector(features: dict[str, float]) -> list[float]:
    """Return features as a list aligned to FEATURE_NAMES."""
    return [float(features.get(name, 0.0)) for name in FEATURE_NAMES]
