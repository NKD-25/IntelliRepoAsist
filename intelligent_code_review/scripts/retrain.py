"""Collect fresh data, merge it into the dataset, and retrain the model.

This is the "live training" spine of the project:

    python scripts/retrain.py                          # uses repos.yaml + artifacts/dataset.jsonl
    python scripts/retrain.py --repos fastapi/fastapi,psf/requests,pallets/flask,citaion

Steps:
  1. Load any existing rows from <--dataset> (deduped by repo + commit + file).
  2. Collect new labeled samples across the repos in <--repo-list>.
  3. Merge (new wins on conflicts), persist the grown JSONL dataset.
  4. Retrain the classifier and overwrite artifacts/model.joblib.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ml.train import collect_dataset, train  # noqa: E402


def _load_rows(path: Path) -> dict[tuple[str, str, str], dict]:
    """Load existing dataset; return {repo, commit_sha, file_path: sample}."""
    if not path.exists():
        return {}
    rows: dict[tuple[str, str, str], dict] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            key = (sample["repo"], sample["commit_sha"], sample["file_path"])
            rows[key] = sample
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect + merge + retrain in one step."
    )
    parser.add_argument("--repo-list", default="repos.yaml",
                        help="YAML/JSON file with a 'repos' key.")
    parser.add_argument("--dataset", default="artifacts/dataset.jsonl",
                        help="Dataset file to grow (JSONL).")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--max-files-per-repo", type=int, default=200)
    parser.add_argument("--model-type", choices=["gradient_boosting", "random_forest"],
                        default="gradient_boosting")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    source = Path(args.repo_list)
    if not source.exists():
        print(f"Repo list file not found: {source}", file=sys.stderr)
        return 1

    dataset_path = Path(args.dataset)

    # 1 + 2. Existing + fresh
    existing = _load_rows(dataset_path)
    print(f"Existing dataset: {len(existing)} rows")

    data = (yaml.safe_load(source.read_text(encoding="utf-8"))
            if source.suffix in {".yaml", ".yml"}
            else json.loads(source.read_text(encoding="utf-8")))
    repos = [r for r in (data.get("repos") or []) if r]
    if not repos:
        print("No 'repos' key found in the list file.", file=sys.stderr)
        return 1

    fresh = collect_dataset(
        repos, max_files_per_repo=args.max_files_per_repo, seed=args.seed
    )

    # 3. Merge, new wins.
    merged: dict[tuple[str, str, str], dict] = dict(existing)
    for sample in fresh:
        key = (sample["repo"], sample["commit_sha"], sample["file_path"])
        merged[key] = sample

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with dataset_path.open("w", encoding="utf-8") as fh:
        for sample in merged.values():
            fh.write(json.dumps(sample) + "\n")

    buggy = sum(1 for s in merged.values() if s["is_buggy"] == 1)
    print(f"Merged dataset: {len(merged)} rows "
          f"(+{len(merged) - len(existing)} new) | buggy={buggy} "
          f"({buggy / max(1, len(merged)):.1%})")

    # 4. Retrain and persist.
    train(list(merged.values()), Path(args.output_dir),
          model_type=args.model_type, seed=args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())