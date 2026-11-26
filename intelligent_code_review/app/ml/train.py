"""Collect data for and train the bug-proneness classifier (Random Forest).

Usage::

    # collect (cached, resumable) + train
    python -m app.ml.train --repos fastapi/fastapi,psf/requests --commits-per-repo 250

    # retrain from an existing dataset without touching the network
    python -m app.ml.train --dataset artifacts/dataset.jsonl

Pipeline
--------
1. **Collect**: list recent non-merge commits per repo, download each
   commit's unified diff, keep only the ``.py`` sections and cache them in
   ``artifacts/raw_commits.jsonl.gz`` (so features can be rebuilt offline).
2. **Label** from the commit subject line:

   - ``1`` (bug fix): ``fix``, ``bug``, ``bugfix``, ``hotfix``, ``crash``,
     ``regression``, ``broken``, ``incorrect``, ``wrong``, ``defect``, ``fault``
   - dropped (ambiguous): fixes to typos / docs / lint / formatting / CI /
     tests, and reverts — they match "fix" but are not product bugs.
   - ``0`` (clean): everything else.

3. **Featurize** each changed Python file with :func:`extract_features`
   (diff-only features, identical to what the live review computes).
4. **Train** a ``RandomForestClassifier``:

   - hold-out test split **grouped by commit** (files of one commit never
     appear in both train and test, avoiding leakage),
   - hyper-parameters tuned by randomized search with
     ``StratifiedGroupKFold`` on the training part, scored by ROC-AUC,
   - decision threshold chosen on out-of-fold training predictions (max F1),
   - evaluated once on the untouched test split, plus a leave-one-repo-out
     check for generalisation to unseen projects,
   - finally refit on all rows and saved with its config + reports.

Limitations
-----------
Labels come from commit messages, so the model learns "does this change
look like a bug fix" — a standard proxy (SZZ-style) for bug-prone code,
but a noisy one.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from app.config import settings
from app.diff_parser import parse_diff
from app.ml.features import FEATURE_NAMES, extract_features

logger = logging.getLogger(__name__)

GITHUB_API = "https://api.github.com"
MODEL_VERSION = "v2.0-random-forest"
MAX_FILES_PER_COMMIT = 10
MAX_DIFF_CHARS = 400_000

# --------------------------------------------------------------------------
# Labelling
# --------------------------------------------------------------------------
_FIX_RE = re.compile(
    r"\b(fix(es|ed|ing)?|bug(s|fix(es)?)?|hotfix|crash(es|ed|ing)?|regressions?"
    r"|broken|incorrect(ly)?|wrong|defects?|faults?)\b",
    re.IGNORECASE,
)
_NOT_A_BUG_RE = re.compile(
    r"\b(typos?|docs?|docstrings?|documentation|readme|changelog|spelling|grammar"
    r"|lint(ing|er)?|flake8|ruff|pylint|black|isort|pre-commit|formatting|reformat"
    r"|whitespace|ci|workflows?|tests?|flaky|coverage)\b",
    re.IGNORECASE,
)
_REVERT_RE = re.compile(r"^\s*revert\b", re.IGNORECASE)
# Django closes every ticket with "Fixed #N -- ..." (features too), so the
# prefix carries no signal; the rest of the subject is labelled normally.
_TICKET_PREFIX_RE = re.compile(r"^(fixed|refs)\s+#\d+(\s*,\s*#\d+)*\s*--\s*", re.IGNORECASE)
# Conventional subject tags (pandas/numpy/sklearn style, gitmoji).
_BUG_TAG_RE = re.compile(r"^(\[?(bug|fix|bugfix|bpo)\]?\s*[:\]]|\U0001F41B)", re.IGNORECASE)
_SKIP_TAG_RE = re.compile(
    r"^(\[?(doc|docs|tst|test|tests|ci|sty|style|typ|bld|build|lint)\]?\s*[:\]]"
    r"|[\U0001F4DD✅\U0001F477\U0001F3A8✏\U0001F4C4])",
    re.IGNORECASE,
)


def label_commit(message: str) -> int | None:
    """Label a commit from its subject line: 1 fix, 0 clean, None ambiguous."""
    subject = (message or "").strip().splitlines()[0].strip() if message else ""
    if not subject or _REVERT_RE.search(subject):
        return None
    subject = _TICKET_PREFIX_RE.sub("", subject)
    if _SKIP_TAG_RE.search(subject):
        return None
    if _BUG_TAG_RE.search(subject):
        return 1
    if _FIX_RE.search(subject):
        return None if _NOT_A_BUG_RE.search(subject) else 1
    return 0


# Backwards-compatible helper used by older scripts/tests.
def _is_bug_fix(message: str) -> bool:
    return label_commit(message) == 1


# --------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------
class GitHubCollector:
    """Small synchronous GitHub API client for dataset collection."""

    def __init__(self, token: str) -> None:
        self.headers = {"Accept": "application/vnd.github+json"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.client = httpx.Client(timeout=60, follow_redirects=True)

    @staticmethod
    def _base_url(repo: str) -> str:
        repo = repo.strip().strip("/").removesuffix(".git")
        if repo.startswith(("http://", "https://")):
            repo = "/".join(repo.split("/")[-2:])
        return f"{GITHUB_API}/repos/{repo}"

    def list_commits(self, repo: str, limit: int = 250) -> list[dict]:
        """Most recent commits for ``repo`` (paginated), newest first."""
        commits: list[dict] = []
        page = 1
        while len(commits) < limit:
            try:
                resp = self.client.get(
                    f"{self._base_url(repo)}/commits",
                    headers=self.headers,
                    params={"per_page": 100, "page": page},
                )
                resp.raise_for_status()
            except Exception as exc:
                logger.warning("Could not list commits for %s: %s", repo, exc)
                break
            batch = resp.json()
            if not batch:
                break
            commits.extend(batch)
            page += 1
        return commits[:limit]

    def commit_diff(self, repo: str, sha: str) -> str:
        """Unified diff for a single commit ('' on failure)."""
        try:
            resp = self.client.get(
                f"{self._base_url(repo)}/commits/{sha}",
                headers={**self.headers, "Accept": "application/vnd.github.v3.diff"},
            )
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            logger.warning("Could not fetch diff for %s@%s: %s", repo, sha, exc)
            return ""


def _python_sections(diff: str) -> str:
    """Keep only the ``diff --git`` sections for .py files."""
    parts = re.split(r"(?m)^(?=diff --git )", diff)
    keep = [p for p in parts if p.startswith("diff --git ") and
            p.splitlines()[0].rstrip().endswith(".py")]
    return "".join(keep)


def _load_cache(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    rows: dict[tuple[str, str], dict] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                rows[(row["repo"], row["commit_sha"])] = row
    return rows


def collect_raw_commits(
    repos: list[str],
    commits_per_repo: int = 250,
    cache_path: Path | None = None,
    workers: int = 8,
) -> list[dict]:
    """Download (or reuse cached) labelled Python diffs for ``repos``."""
    cache_path = cache_path or settings.model_dir / "raw_commits.jsonl.gz"
    cache = _load_cache(cache_path)
    if not settings.github_enabled:
        logger.warning("GITHUB_TOKEN not set; unauthenticated requests are rate limited.")
    collector = GitHubCollector(settings.GITHUB_TOKEN)

    todo: list[tuple[str, dict, int]] = []
    for repo in repos:
        commits = collector.list_commits(repo, commits_per_repo)
        kept = 0
        for c in commits:
            if len(c.get("parents", [])) > 1:  # merge commit
                continue
            label = label_commit(c.get("commit", {}).get("message", ""))
            if label is None:
                continue
            kept += 1
            if (repo, c["sha"]) not in cache:
                todo.append((repo, c, label))
        print(f"{repo}: {len(commits)} commits listed, {kept} labelled")

    print(f"Fetching {len(todo)} new diffs ({len(cache)} cached) ...")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_path, "at", encoding="utf-8") as out, \
            ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(collector.commit_diff, repo, c["sha"]): (repo, c, label)
            for repo, c, label in todo
        }
        for i, fut in enumerate(as_completed(futures), 1):
            repo, c, label = futures[fut]
            row = {
                "repo": repo,
                "commit_sha": c["sha"],
                "message": c.get("commit", {}).get("message", "").splitlines()[0][:200],
                "date": c.get("commit", {}).get("author", {}).get("date"),
                "is_buggy": label,
                "diff": _python_sections(fut.result())[:MAX_DIFF_CHARS],
            }
            out.write(json.dumps(row) + "\n")
            cache[(repo, c["sha"])] = row
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}")

    wanted = set(repos)
    return [r for r in cache.values() if r["repo"] in wanted]


def build_samples(raw_commits: list[dict]) -> list[dict]:
    """Turn cached commit diffs into one labelled feature row per .py file."""
    from app.static_analysis import analyze_source

    samples: list[dict] = []
    for row in raw_commits:
        if not row.get("diff"):
            continue
        try:
            files = parse_diff(row["diff"])
        except ValueError:
            continue
        usable = [
            fc for fc in files
            if fc.path.endswith(".py") and not fc.is_deleted_file
            and not fc.is_binary and fc.hunks
        ]
        if not usable:
            continue
        for fc in usable[:MAX_FILES_PER_COMMIT]:
            issues, _ = analyze_source(fc.new_content())
            feats = extract_features(fc, issues, files_in_change=len(usable))
            samples.append({
                "file_path": fc.path,
                "features": feats,
                "is_buggy": int(row["is_buggy"]),
                "repo": row["repo"],
                "commit_sha": row["commit_sha"],
                "message": row.get("message", "")[:120],
            })
    return samples


def collect_dataset(
    repos: list[str],
    commits_per_repo: int = 250,
    seed: int = 42,  # kept for CLI compatibility
) -> list[dict]:
    """Collect labelled feature rows across ``repos``."""
    return build_samples(collect_raw_commits(repos, commits_per_repo))


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
PARAM_GRID = {
    "n_estimators": [300, 500, 800],
    "max_depth": [None, 8, 12, 16, 24],
    "min_samples_leaf": [1, 2, 4, 8, 16],
    "max_features": ["sqrt", "log2", 0.3, 0.5],
    "class_weight": ["balanced", "balanced_subsample"],
}


def _frame(samples: list[dict]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    X = pd.DataFrame([s["features"] for s in samples])
    missing = [n for n in FEATURE_NAMES if n not in X.columns]
    if missing:
        raise RuntimeError(
            f"Dataset is missing features {missing}; rebuild it with the current "
            "feature extractor (python -m app.ml.train --rebuild-features)."
        )
    X = X[FEATURE_NAMES].astype(float)
    y = np.array([s["is_buggy"] for s in samples], dtype=int)
    groups = np.array([s["commit_sha"] for s in samples])
    repos = np.array([s["repo"] for s in samples])
    return X, y, groups, repos


def _best_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[int(np.argmax(f1))])


def _scores(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import (
        accuracy_score, average_precision_score, balanced_accuracy_score,
        confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    )

    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "majority_baseline_accuracy": float(max(y_true.mean(), 1 - y_true.mean())),
        "positive_rate": float(y_true.mean()),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def train(
    samples: list[dict],
    output_dir: Path,
    seed: int = 42,
    n_iter: int = 30,
    model_type: str = "random_forest",  # kept for CLI compatibility
) -> dict:
    """Tune, evaluate and persist the Random Forest. Returns the config dict."""
    import joblib
    import sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import (
        LeaveOneGroupOut, RandomizedSearchCV, StratifiedGroupKFold, cross_val_predict,
    )

    if not samples:
        raise RuntimeError("No samples; cannot train.")
    output_dir.mkdir(parents=True, exist_ok=True)
    X, y, groups, repos = _frame(samples)
    print(f"Rows: {len(y)}  commits: {len(set(groups))}  repos: {len(set(repos))}  "
          f"buggy: {y.mean():.1%}")

    # 1) Hold-out test split, grouped by commit and stratified by label.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(outer.split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]
    g_tr = groups[train_idx]

    # 2) Hyper-parameter search on the training part only.
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=seed, n_jobs=-1),
        PARAM_GRID, n_iter=n_iter, scoring="roc_auc", cv=inner,
        random_state=seed, n_jobs=1, refit=True,
    )
    search.fit(X_tr, y_tr, groups=g_tr)
    best_params = search.best_params_
    print(f"Best CV ROC-AUC: {search.best_score_:.3f}  params: {best_params}")

    # 3) Decision threshold from out-of-fold predictions on training data.
    oof = cross_val_predict(
        RandomForestClassifier(random_state=seed, n_jobs=-1, **best_params),
        X_tr, y_tr, groups=g_tr, cv=inner, method="predict_proba",
    )[:, 1]
    threshold = _best_threshold(y_tr, oof)

    # 4) One-shot evaluation on the untouched test commits.
    model = search.best_estimator_
    test_proba = model.predict_proba(X_te)[:, 1]
    test_metrics = _scores(y_te, test_proba, threshold)

    # 5) Generalisation to unseen repositories.
    repo_aucs: dict[str, float] = {}
    for tr, te in LeaveOneGroupOut().split(X, y, repos):
        if len(set(y[te])) < 2:
            continue
        m = RandomForestClassifier(random_state=seed, n_jobs=-1, **best_params)
        m.fit(X.iloc[tr], y[tr])
        repo_aucs[str(repos[te][0])] = float(
            roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1])
        )

    perm = permutation_importance(
        model, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=seed, n_jobs=-1
    )
    importance = sorted(
        zip(FEATURE_NAMES, perm.importances_mean.tolist()), key=lambda t: -t[1]
    )

    # 6) Final model: same settings, fit on every row.
    final = RandomForestClassifier(random_state=seed, n_jobs=-1, **best_params)
    final.fit(X, y)

    config = {
        "model_version": MODEL_VERSION,
        "algorithm": "RandomForestClassifier",
        "feature_names": FEATURE_NAMES,
        "threshold": round(threshold, 4),
        "best_params": best_params,
        "cv_roc_auc": float(search.best_score_),
        "n_samples": int(len(y)),
        "n_commits": int(len(set(groups))),
        "n_repos": int(len(set(repos))),
        "class_distribution": {"buggy": int(y.sum()), "clean": int((1 - y).sum())},
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "test_metrics": test_metrics,
        "leave_one_repo_out_roc_auc": repo_aucs,
        "leave_one_repo_out_mean_roc_auc": float(np.mean(list(repo_aucs.values()))),
        "permutation_importance": dict(importance),
        "sklearn_version": sklearn.__version__,
        "evaluation": "test split grouped by commit; final model refit on all rows",
    }
    (output_dir / "feature_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    joblib.dump(final, str(output_dir / "model.joblib"))
    _save_plots(output_dir / "reports", y_te, test_proba, threshold, importance)

    tm = test_metrics
    print("=" * 60)
    print(f"Threshold (max-F1 on OOF train): {threshold:.3f}")
    print(f"Test  ROC-AUC {tm['roc_auc']:.3f} | PR-AUC {tm['pr_auc']:.3f} "
          f"(base rate {tm['positive_rate']:.3f})")
    print(f"Test  accuracy {tm['accuracy']:.3f} (majority baseline "
          f"{tm['majority_baseline_accuracy']:.3f}) | balanced acc {tm['balanced_accuracy']:.3f}")
    print(f"Test  precision {tm['precision']:.3f} | recall {tm['recall']:.3f} | F1 {tm['f1']:.3f}")
    print(f"Confusion matrix [[TN FP] [FN TP]]: {tm['confusion_matrix']}")
    print(f"Leave-one-repo-out mean ROC-AUC: {config['leave_one_repo_out_mean_roc_auc']:.3f}")
    print("Top permutation importances (drop in test ROC-AUC):")
    for name, val in importance[:8]:
        print(f"  {name:<24} {val:.4f}")
    print("=" * 60)
    print(f"Saved {output_dir / 'model.joblib'} and feature_config.json")
    return config


def _save_plots(out: Path, y_te, proba, threshold: float, importance) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
    except Exception as exc:  # pragma: no cover - plotting is optional
        logger.warning("Skipping plots: %s", exc)
        return
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_te, (proba >= threshold).astype(int), display_labels=["clean", "buggy"],
        cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_title(f"Random Forest - test confusion matrix (t={threshold:.2f})")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    RocCurveDisplay.from_predictions(y_te, proba, ax=axes[0], name="Random Forest")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC curve (test)")
    PrecisionRecallDisplay.from_predictions(y_te, proba, ax=axes[1], name="Random Forest")
    axes[1].axhline(float(np.mean(y_te)), color="k", ls="--", lw=1, label="base rate")
    axes[1].set_title("Precision-recall curve (test)")
    fig.tight_layout(); fig.savefig(out / "roc_pr_curves.png", dpi=150); plt.close(fig)

    top = importance[:15][::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh([n for n, _ in top], [v for _, v in top], color="#2878b5")
    ax.set_xlabel("Mean drop in test ROC-AUC when shuffled")
    ax.set_title("Random Forest - permutation importance")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(samples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.ml.train",
        description="Collect data and train the Random Forest bug-proneness model.",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--repos", help="Comma-separated org/repo list to collect from.")
    src.add_argument("--dataset", help="Existing dataset.jsonl to train on (no network).")
    src.add_argument("--rebuild-features", action="store_true",
                     help="Recompute features from the cached raw diffs, then train.")
    parser.add_argument("--commits-per-repo", "--max-files-per-repo", type=int, default=250,
                        dest="commits_per_repo")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--n-iter", type=int, default=30, help="Random-search iterations.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-type", default="random_forest", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(args.output_dir)

    if args.dataset:
        samples = _read_jsonl(Path(args.dataset))
    else:
        if args.repos:
            repos = [r.strip() for r in args.repos.split(",") if r.strip()]
            raw = collect_raw_commits(repos, args.commits_per_repo)
        else:
            raw = list(_load_cache(settings.model_dir / "raw_commits.jsonl.gz").values())
        samples = build_samples(raw)
        write_jsonl(samples, out / "dataset.jsonl")
        print(f"Wrote {len(samples)} rows -> {out / 'dataset.jsonl'}")

    train(samples, out, seed=args.seed, n_iter=args.n_iter)
    return 0


if __name__ == "__main__":
    sys.exit(main())
