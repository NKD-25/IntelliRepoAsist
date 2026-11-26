"""Command-line interface entry point.

Usage::

    python -m review_cli --pr https://github.com/org/repo/pull/42
    python -m review_cli --repo https://github.com/org/repo --base main --head feature
    python -m review_cli --diff changes.diff
    python -m review_cli --pr <url> --json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from app.service import run_review_for_request
from app.schemas import ReviewRequest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m review_cli",
        description="Intelligent Code Review Assistant — CLI.",
    )
    source = parser.add_argument_group("input source (pick exactly one)")
    source.add_argument("--pr", help="GitHub pull request URL.")
    source.add_argument("--repo", help="GitHub repository URL.")
    source.add_argument("--base", default="main", help="Base ref/SHA (with --repo).")
    source.add_argument("--head", help="Head ref/SHA (with --repo).")
    source.add_argument("--diff", help="Path to a file containing a unified diff.")

    parser.add_argument(
        "--language",
        default="python",
        help="Primary language of the changed code.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the raw JSON review response.",
    )
    return parser


def build_request(args: argparse.Namespace) -> ReviewRequest:
    """Translate CLI args into a ReviewRequest."""
    if args.pr:
        return ReviewRequest(diff=None, pr_url=args.pr, language=args.language)

    if args.repo:
        if not args.head:
            raise SystemExit("--repo requires --head (and optionally --base).")
        return ReviewRequest(
            repo_url=args.repo,
            base_commit=args.base,
            head_commit=args.head,
            language=args.language,
        )

    if args.diff:
        path = Path(args.diff)
        if not path.exists():
            raise SystemExit(f"Diff file not found: {args.diff}")
        content = path.read_text(encoding="utf-8")
        return ReviewRequest(diff=content, language=args.language)

    raise SystemExit(
        "Provide one source: --pr <url>, --repo <url> --head <ref>, or --diff <file>."
    )


def _print_fancy(result) -> None:
    """Human-friendly review report."""
    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(result.summary)
    print()

    print("=" * 72)
    print("TOP RISKS")
    print("=" * 72)
    if result.top_risks:
        for idx, risk in enumerate(result.top_risks, start=1):
            print(f"  {idx}. {risk}")
    else:
        print("  (none)")
    print()

    print("=" * 72)
    print("FILES")
    print("=" * 72)
    from app.ml.model import decision_threshold, is_high_risk

    print(f"  (model {result.model_version}, flag threshold {decision_threshold():.2f})")
    for f in result.files:
        flag = "  [HIGH RISK]" if is_high_risk(f.bug_proneness) else ""
        print(f"\n  {f.path}  —  bug proneness: {f.bug_proneness:.3f}{flag}")
        print(
            f"      lines +{f.metrics.lines_added}/-{f.metrics.lines_deleted}"
            f", hunks: {f.metrics.hunk_count}"
            f", complexity: {f.metrics.cyclomatic_complexity}"
        )
        if f.issues:
            for issue in f.issues:
                loc = f":{issue.line}" if issue.line else ""
                print(
                    f"      [{issue.severity}] {issue.type}{loc}: {issue.message}"
                )
                if issue.suggestion:
                    print(f"          suggestion: {issue.suggestion}")
        else:
            print("      no issues flagged")

    print()
    print(f"Model version: {result.model_version}  |  language: {result.language}")


def main(argv: list[str] | None = None) -> int:
    # Windows cp1252 consoles mangle Unicode from the LLM; force UTF-8.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        request = build_request(args)
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return 1

    result = asyncio.run(run_review_for_request(request))

    if args.json:
        print(json.dumps(result.model_dump(), indent=2, default=str))
    else:
        _print_fancy(result)

    return 0


if __name__ == "__main__":
    sys.exit(main())