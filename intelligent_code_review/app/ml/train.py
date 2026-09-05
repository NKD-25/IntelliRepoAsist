"""Train the bug-proneness classifier.

Usage::

    python -m app.ml.train \
        --repos fastapi/fastapi,psf/requests,pallets/flask \
        --output-dir artifacts \
        --max-files-per-repo 200

Labeling heuristics
-------------------
A commit is treated as a *bug fix* when its message contains one of:
``fix``, ``bug``, ``issue #``, ``patch``, ``error``, ``crash``, ``defect``,
``fault``, ``resolve``, ``repair``. Files touched by such commits get label
``is_buggy=1``; files from other (recent) commits get ``is_buggy=0``.

Limitations
-----------
- Message-signal labeling is noisy; a fix commit's changed files are not
  necessarily buggy in the sense we want, and non-fix commits can also
  introduce bugs.
- Only Python files are scored; languages without a Python analyzer are
  skipped.
- History features (churn, authors, bug_count) are approximated from the
  commit's own stats (added/deleted lines) since full git history requires
  clone access.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from app.config import settings
from app.diff_parser import FileChange, parse_diff
from app.ml.features import FEATURE_NAMES, extract_features
from app.schemas import Metrics

logger = logging.getLogger(__name__)

BUG_FIX_REGEXES = [
    re.compile(r"fix(es|ed|ing)?\b", re.IGNORECASE),
    re.compile(r"\bbug(s)?\b", re.IGNORECASE),
    re.compile(r"issue\s*#\d+", re.IGNORECASE),
    re.compile(r"\bpatch\b", re.IGNORECASE),
    re.compile(r"\berror(s)?\b", re.IGNORECASE),
    re.compile(r"\bcrash(es)?\b", re.IGNORECASE),
    re.compile(r"\bdefect(s)?\b", re.IGNORECASE),
    re.compile(r"\bfault(s)?\b", re.IGNORECASE),
    re.compile(r"\bresolve(s|d)?\b", re.IGNORECASE),
    re.compile(r"\brepair(s|ed)?\b", re.IGNORECASE),
]

GITHUB_API = "https://api.github.com"


def _is_bug_fix(message: str) -> bool:
    return any(rx.search(message) for rx in BUG_FIX_REGEXES)


class GitHubCollector:
    """Small synchronous GitHub API client for dataset collection."""

    def __init__(self, token: str) -> None:
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.headers["Accept"] = "application/vnd.github+json"

    @classmethod
    def _diff_headers(cls) -> dict[str, str]:
        # GitHub ignores ?media_type for commit diffs; request a text patch
        # with the dedicated Accept header instead.
        return {"Accept": "application/vnd.github.v3.diff"}

    @staticmethod
    def _base_url(repo: str) -> str:
        repo = repo.strip().strip("/")
        if repo.startswith(("http://", "https://")):
            repo = "/".join(repo.split("/")[-2:])
        return f"{GITHUB_API}/repos/{repo}"

    def list_commits(self, repo: str, per_page: int = 100) -> list[dict]:
        """Fetch the most recent commits for a repo."""
        url = f"{self._base_url(repo)}/commits"
        try:
            resp = httpx.get(
                url,
                headers=self.headers,
                params={"per_page": min(per_page, 100)},
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            logger.warning("Could not list commits for %s: %s", repo, exc)
            return []

    def commit_diff(self, repo: str, sha: str) -> str:
        """Fetch the unified diff for a single commit."""
        url = f"{self._base_url(repo)}/commits/{sha}"
        try:
            resp = httpx.get(
                url,
                headers={**self.headers, **self._diff_headers()},
                timeout=60,
            )
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            logger.warning("Could not fetch diff for %s@%s: %s", repo, sha, exc)
            return ""


def _build_sample(
    collector: GitHubCollector,
    repo: str,
    commit: dict,
    is_buggy: int,
) -> list[dict]:
    """Convert one commit into labeled feature rows."""
    sha = commit.get("sha", "")
    message = commit.get("commit", {}).get("message", "")
    diff = collector.commit_diff(repo, sha)
    if not diff:
        return []

    samples: list[dict] = []
    usable_files: list[FileChange] = []
    try:
        files = parse_diff(diff)
    except ValueError:
        return []

    for fc in files:
        if fc.path.endswith(".py") and fc.new_content().strip():
            usable_files.append(fc)

    if not usable_files:
        return []

    # Approximate history from commit stats.
    added = len(commit.get("files", []))
    total_lines = 0
    for f in commit.get("files", []):
        total_lines += f.get("additions", 0) + f.get("deletions", 0)

    for fc in usable_files[:20]:
        from app.static_analysis import analyze_source

        issues, metrics = analyze_source(fc.new_content())
        metrics = Metrics(**metrics.model_dump())
        metrics.lines_added = fc.lines_added
        metrics.lines_deleted = fc.lines_deleted
        history = {
            "churn_30d": float(total_lines / max(1, len(commit.get("files", [])))),
            "churn_90d": 0.0,
            "num_authors_30d": 0.0,
            "bug_count_6m": float(added),
        }
        feats = extract_features(fc, issues, metrics, history=history)
        samples.append(
            {
                "file_path": fc.path,
                "features": feats,
                "is_buggy": is_buggy,
                "repo": repo,
                "commit_sha": sha,
                "message": message[:120],
            }
        )
    return samples


def collect_dataset(
    repos: list[str],
    max_files_per_repo: int = 200,
    seed: int = 42,
) -> list[dict]:
    """Collect labeled samples across repos."""
    if not settings.github_enabled:
        logger.warning(
            "GITHUB_TOKEN not set; unauthenticated requests may hit rate limits."
        )
    random.seed(seed)
    collector = GitHubCollector(settings.GITHUB_TOKEN)
    all_samples: list[dict] = []

    for repo in repos:
        print(f"Collecting {repo} ...")
        commits = collector.list_commits(repo)
        bug_fixes = [c for c in commits if _is_bug_fix(c.get("commit", {}).get("message", ""))]
        non_fixes = [c for c in commits if not _is_bug_fix(c.get("commit", {}).get("message", ""))]

        if not commits:
            continue

        # Oversample fixes: if there are too few, mix in non-fixes.
        target = max(1, min(max_files_per_repo, len(commits)))
        chosen_fixes = random.sample(bug_fixes, min(len(bug_fixes), max(1, target // 2)))
        chosen_non = random.sample(non_fixes, min(len(non_fixes), target - len(chosen_fixes)))

        for commit in chosen_fixes:
            all_samples.extend(_build_sample(collector, repo, commit, is_buggy=1))
        for commit in chosen_non:
            all_samples.extend(_build_sample(collector, repo, commit, is_buggy=0))

    return all_samples


def train(
    samples: list[dict],
    output_dir: Path,
    model_type: str = "gradient_boosting",
    test_size: float = 0.2,
    seed: int = 42,
) -> dict:
    """Fit, evaluate, and persist the classifier. Returns metrics summary."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not samples:
        raise RuntimeError("No samples collected; cannot train.")

    df = pd.DataFrame(
        [s["features"] for s in samples]
    )
    y = np.array([s["is_buggy"] for s in samples], dtype=int)

    # Feature order must match FEATURE_NAMES for prediction-time alignment.
    X = df[FEATURE_NAMES].to_numpy(dtype=float)\
        if all(n in df.columns for n in FEATURE_NAMES) \
        else df.to_numpy(dtype=float)

    from sklearn.ensemble import (
        GradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    if model_type == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=400, max_depth=12, random_state=seed, class_weight="balanced"
        )
        algorithm = "random_forest"
    else:
        clf = GradientBoostingClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, random_state=seed
        )
        algorithm = "gradient_boosting"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    try:
        y_proba = clf.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc_auc = float("nan")

    import joblib

    feature_config = {
        "feature_names": FEATURE_NAMES,
        "algorithm": algorithm,
        "trained_sample_count": int(len(samples)),
        "class_distribution": {
            "buggy": int(y.sum()),
            "clean": int((1 - y).sum()),
        },
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
    }

    (output_dir / "feature_config.json").write_text(
        json.dumps(feature_config, indent=2), encoding="utf-8"
    )
    joblib.dump(clf, str(output_dir / "model.joblib"))

    print("=" * 60)
    print("Class distribution:")
    print(f"  buggy (1): {int(y.sum())}")
    print(f"  clean (0): {int((1 - y).sum())}")
    print(f"  total:     {len(samples)}")
    print(f"\nTest accuracy: {accuracy:.3f}")
    print(f"ROC-AUC:       {roc_auc:.3f}")
    print("\nTop 10 feature importances:")
    importances = clf.feature_importances_
    order = np.argsort(importances)[::-1][:10]
    for idx in order:
        print(f"  {FEATURE_NAMES[idx]:<28} {importances[idx]:.4f}")
    print("=" * 60)
    print(f"Saved model -> {output_dir / 'model.joblib'}")
    print(f"Saved config -> {output_dir / 'feature_config.json'}")

    return feature_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.ml.train",
        description="Train the bug-proneness classifier from GitHub data.",
    )
    parser.add_argument(
        "--repos",
        required=True,
        help="Comma-separated org/repo list, e.g. fastapi/fastapi,psf/requests",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts",
        help="Directory for model.joblib + feature_config.json",
    )
    parser.add_argument(
        "--max-files-per-repo",
        type=int,
        default=200,
        help="Cap on labeled samples taken per repo (default 200).",
    )
    parser.add_argument(
        "--model-type",
        choices=["gradient_boosting", "random_forest"],
        default="gradient_boosting",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default 42)."
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    repos = [r.strip() for r in args.repos.split(",") if r.strip()]
    samples = collect_dataset(repos, args.max_files_per_repo, args.seed)
    train(samples, Path(args.output_dir), args.model_type, seed=args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())