"""Feature extraction for the bug-proneness model.

Every file being reviewed is reduced to a fixed-length numeric feature
vector. The names here must match ``artifacts/feature_config.json`` produced
by the training script so that loaded models are applied to identical
columns.
"""

from __future__ import annotations

from typing import Any

from app.diff_parser import FileChange
from app.schemas import Issue, Metrics

# Canonical feature name list. Order here defines DataFrame column order used
# by training. Keep in sync with the heuristic in model.py.
FEATURE_NAMES: list[str] = [
    "lines_added",
    "lines_deleted",
    "hunk_count",
    "is_new_file",
    "cyclomatic_complexity",
    "nesting_depth",
    "sloc",
    "num_imports",
    "num_functions",
    "num_classes",
    "risky_api_count",
    "has_eval_exec",
    "has_unsafe_yaml",
    "has_hardcoded_secret",
    "has_unsafe_deserialization",
    "has_sql_injection",
    "churn_30d",
    "churn_90d",
    "num_authors_30d",
    "bug_count_6m",
    "lines_ratio",  # added / max(added+deleted, 1)
]

# Default history values used when no history is available.
DEFAULT_HISTORY: dict[str, float] = {
    "churn_30d": 0.0,
    "churn_90d": 0.0,
    "num_authors_30d": 0.0,
    "bug_count_6m": 0.0,
}


def extract_features(
    file_change: FileChange,
    issues: list[Issue],
    metrics: Metrics,
    history: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Build the canonical feature dict for a changed file.

    Args:
        file_change: Parsed diff entry for the file.
        issues: All static-analysis findings for the file's new content.
        metrics: Structure metrics (complexity, sloc, etc.).
        history: Optional dict with keys churn_30d, churn_90d,
            num_authors_30d, bug_count_6m.

    Returns:
        A dict with exactly ``FEATURE_NAMES`` keys mapped to floats.
    """
    history = {**DEFAULT_HISTORY, **(history or {})}

    issue_types = {i.type for i in issues}
    has_eval_exec = any(
        t in {"dangerous_eval", "dangerous_input"} for t in issue_types
    ) or bool(
        _has_eval_exec_from_source(file_change)
    )

    features: dict[str, float] = {
        "lines_added": float(file_change.lines_added),
        "lines_deleted": float(file_change.lines_deleted),
        "hunk_count": float(file_change.hunk_count),
        "is_new_file": float(file_change.is_new_file),
        "cyclomatic_complexity": float(metrics.cyclomatic_complexity or 0),
        "nesting_depth": float(metrics.nesting_depth),
        "sloc": float(metrics.sloc or 0),
        "num_imports": float(metrics.num_imports or 0),
        "num_functions": float(metrics.num_functions or 0),
        "num_classes": float(metrics.num_classes or 0),
        "risky_api_count": float(metrics.risky_api_count),
        "has_eval_exec": float(has_eval_exec),
        "has_unsafe_yaml": float("unsafe_yaml" in issue_types),
        "has_hardcoded_secret": float("hardcoded_secret" in issue_types),
        "has_unsafe_deserialization": float(
            "unsafe_deserialization" in issue_types
        ),
        "has_sql_injection": float("sql_injection" in issue_types),
        "churn_30d": float(history.get("churn_30d", 0)),
        "churn_90d": float(history.get("churn_90d", 0)),
        "num_authors_30d": float(history.get("num_authors_30d", 0)),
        "bug_count_6m": float(history.get("bug_count_6m", 0)),
        "lines_ratio": _lines_ratio(file_change),
    }

    # Guard: always return exactly FEATURE_NAMES in FEATURE_NAMES order.
    return {name: features[name] for name in FEATURE_NAMES}


def feature_vector(features: dict[str, float]) -> list[float]:
    """Return features as a list aligned to FEATURE_NAMES."""
    return [features[name] for name in FEATURE_NAMES]


def _lines_ratio(file_change: FileChange) -> float:
    added = file_change.lines_added
    deleted = file_change.lines_deleted
    total = added + deleted
    if total <= 0:
        return 0.0
    return added / total


def _has_eval_exec_from_source(file_change: FileChange) -> bool:
    """Fallback: peek at the reconstructed source for eval/exec calls."""
    from app.static_analysis import analyze_source

    content = file_change.new_content()
    if not content.strip():
        return False
    issues, _ = analyze_source(content)
    return any(i.type in {"dangerous_eval", "dangerous_input"} for i in issues)


def history_defaults() -> dict[str, float]:
    """Return a copy of DEFAULT_HISTORY."""
    return dict(DEFAULT_HISTORY)