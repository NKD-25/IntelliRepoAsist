"""Generate a demo training dataset for presentations & EDA.

This synthetic dataset uses the exact same schema that
``scripts/collect_dataset.py`` produces (one JSON object per line with the
``FEATURE_NAMES`` feature set + ``is_buggy`` label). It is generated with a
fixed random seed so graphs are reproducible.

Purpose
-------
The CE-1 presentation needs a dataset to analyse even before the user has
collected real data from GitHub. Swap in real data later with::

    python scripts/collect_dataset.py repos.yaml --output artifacts/dataset.jsonl

then re-run ``scripts/eda.py`` on it -- the graphs regenerate identically.

Run::

    python scripts/generate_demo_dataset.py --output artifacts/dataset_demo.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

REPOS = [
    "fastapi/fastapi",
    "psf/requests",
    "pallets/flask",
    "tiangolo/sqlmodel",
]

# Realistic Python source file names per repo.
FILE_NAMES = {
    "fastapi/fastapi": [
        "fastapi/routing.py", "fastapi/dependencies/utils.py",
        "fastapi/openapi/utils.py", "fastapi/params.py",
        "fastapi/applications.py", "fastapi/security/utils.py",
    ],
    "psf/requests": [
        "requests/models.py", "requests/sessions.py", "requests/api.py",
        "requests/adapters.py", "requests/utils.py", "requests/auth.py",
    ],
    "pallets/flask": [
        "flask/app.py", "flask/routing.py", "flask/config.py",
        "flask/helpers.py", "flask/sessions.py", "flask/json/__init__.py",
    ],
    "tiangolo/sqlmodel": [
        "sqlmodel/main.py", "sqlmodel/orm/relationships.py",
        "sqlmodel/fields.py", "sqlmodel/types.py",
    ],
}


def _latent_risk(rng: np.random.Generator) -> float:
    """Sample a continuous latent bug risk in [0, 1]."""
    risk = rng.beta(1.5, 2.5)  # skewed low, occasionally high
    return float(risk)


def _sample_features(rng: np.random.Generator, latent: float, repo: str) -> dict:
    """Generate one feature dict whose signal correlates with latent risk."""
    repo_idx = REPOS.index(repo)

    lines_added = max(0, int(rng.lognormal(mean=1.5 + 3.5 * latent, sigma=1.4)))
    lines_deleted = max(0, int(rng.lognormal(mean=0.8 + 2.0 * latent, sigma=1.2)))
    hunks = max(1, int(rng.poisson(1.0 + 4.0 * latent)))
    is_new = int(rng.random() < 0.15)

    sloc = max(1, int(rng.lognormal(mean=3.0 + 2.2 * latent, sigma=1.2)))
    cyc = max(1, int(rng.poisson(2.5 + 9.0 * latent)))
    nesting = min(9, max(0, int(rng.poisson(0.8 + 2.2 * latent))))
    num_imp = max(0, int(rng.poisson(2.0 + 1.5 * latent)))
    num_fun = max(0, int(rng.poisson(1.0 + 2.5 * latent)))
    num_cls = max(0, int(rng.poisson(0.2 + 0.4 * latent)))

    risky_api = max(0, int(rng.poisson(0.5 + 2.8 * latent)))
    has_eval = int(rng.random() < 0.03 * (1 + latent))
    has_yaml = int(rng.random() < 0.04 * (1 + latent))
    has_secret = int(rng.random() < 0.05 * (1 + latent))
    has_pickle = int(rng.random() < 0.03 * (1 + latent))
    has_sqli = int(rng.random() < 0.06 * (1 + latent))

    churn_30 = max(0, int(rng.lognormal(mean=1.0 + 4.0 * latent, sigma=1.1)))
    churn_90 = max(churn_30, int(rng.lognormal(mean=2.0 + 8.0 * latent, sigma=1.2)))
    authors = max(1, int(rng.poisson(1.0 + 2.0 * latent)))
    bugs_6m = max(0, int(rng.poisson(0.3 + 3.5 * latent)))

    total = lines_added + lines_deleted
    lines_ratio = lines_added / total if total > 0 else 0.5

    return {
        "lines_added": float(lines_added),
        "lines_deleted": float(lines_deleted),
        "hunk_count": float(hunks),
        "is_new_file": float(is_new),
        "cyclomatic_complexity": float(cyc),
        "nesting_depth": float(nesting),
        "sloc": float(sloc),
        "num_imports": float(num_imp),
        "num_functions": float(num_fun),
        "num_classes": float(num_cls),
        "risky_api_count": float(risky_api),
        "has_eval_exec": float(has_eval),
        "has_unsafe_yaml": float(has_yaml),
        "has_hardcoded_secret": float(has_secret),
        "has_unsafe_deserialization": float(has_pickle),
        "has_sql_injection": float(has_sqli),
        "churn_30d": float(churn_30),
        "churn_90d": float(churn_90),
        "num_authors_30d": float(authors),
        "bug_count_6m": float(bugs_6m),
        "lines_ratio": float(round(lines_ratio, 4)),
    }


def generate(n_samples: int = 1500, seed: int = 42) -> list[dict]:
    """Return ``n_samples`` labeled samples in collect_dataset.py format."""
    rng = np.random.default_rng(seed)
    random.seed(seed)
    samples: list[dict] = []

    for i in range(n_samples):
        repo = REPOS[i % len(REPOS)]
        names = FILE_NAMES[repo]
        latent = _latent_risk(rng)
        is_buggy = int(rng.random() < min(1.0, latent * 0.75 + 0.05))

        file_path = f"{names[i % len(names)]}"
        features = _sample_features(rng, latent, repo)
        samples.append({
            "file_path": file_path,
            "features": features,
            "is_buggy": is_buggy,
            "repo": repo,
            "commit_sha": f"demo{seed}{i:06d}",
        })
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate demo training dataset.")
    parser.add_argument("--output", default="artifacts/dataset_demo.jsonl")
    parser.add_argument("--n-samples", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    samples = generate(n_samples=args.n_samples, seed=args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")

    buggy = sum(1 for s in samples if s["is_buggy"])
    print(f"Wrote {len(samples)} samples -> {output}")
    print(f"Class balance: buggy={buggy} ({(buggy / len(samples)):.1%}), "
          f"clean={len(samples) - buggy} ({(1 - buggy / len(samples)):.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())