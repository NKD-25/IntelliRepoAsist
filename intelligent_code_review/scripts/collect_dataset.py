"""Collect a labeled JSONL dataset for offline training.

Usage::

    python scripts/collect_dataset.py repos.yaml --output data.jsonl \
        --max-files-per-repo 200

``repos.yaml`` looks like::

    repos:
      - fastapi/fastapi
      - psf/requests
      - pallets/flask

Each output line is a JSON object::

    {"file_path": "...", "features": {...}, "is_buggy": 0|1,
     "repo": "...", "commit_sha": "..."}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ml.train import collect_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect labeled feature dataset from GitHub repos as JSONL."
    )
    parser.add_argument("repo_list", help="Path to YAML/JSON file with a 'repos' key.")
    parser.add_argument("--output", required=True, help="Output .jsonl path.")
    parser.add_argument("--commits-per-repo", "--max-files-per-repo", type=int,
                        default=250, dest="max_files_per_repo",
                        help="Recent commits to examine per repo.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    source = Path(args.repo_list)
    if not source.exists():
        print(f"Repo list file not found: {source}", file=sys.stderr)
        return 1

    if source.suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
    else:
        data = json.loads(source.read_text(encoding="utf-8"))

    repos = data.get("repos") or []
    if not repos:
        print("No 'repos' key found in the list file.", file=sys.stderr)
        return 1

    samples = collect_dataset(
        repos, commits_per_repo=args.max_files_per_repo, seed=args.seed
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample) + "\n")

    print(f"Wrote {len(samples)} samples to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())