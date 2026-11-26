"""Core review orchestrator shared by the API and the CLI.

:func:`run_review` is the single entry point used by ``/review``, the
webhook background task, and ``python -m review_cli``:

    1. Parse the diff into :class:`FileChange` objects.
    2. For each changed file run static analysis (bandit/pylint/radon +
       custom AST detectors).
    3. Compute ML features and predict bug-proneness.
    4. Generate a plain-English summary with the LLM (or fallback).
    5. Return a :class:`ReviewResponse`.
"""

from __future__ import annotations

import logging
from typing import Awaitable

from app import diff_parser
from app.llm_summary import get_llm_client
from app.ml import features as feat
from app.ml import model as model_api
from app.schemas import (
    FileReport,
    Metrics,
    ReviewRequest,
    ReviewResponse,
)
from app.static_analysis import run_static_analysis

logger = logging.getLogger(__name__)


def _build_review_context(
    files: list[FileReport],
    repo_url: str | None,
    pr_url: str | None,
) -> dict:
    """Assemble the dict passed to the LLM prompt builder."""
    top = sorted(
        files, key=lambda f: (f.bug_proneness, len(f.issues)), reverse=True
    )[:8]
    return {
        "repo_url": repo_url or "",
        "pr_url": pr_url or "",
        "files": [f.model_dump() for f in files],
        "top_risky_files": [f.model_dump() for f in top],
    }


def _native_summary_from_context(context: dict) -> tuple[str, list[str]]:
    """Build a readable off-LLM summary + risks from context."""
    files = context.get("files", [])
    if not files:
        return "No changed files to summarize.", []
    lines = []
    for f in files:
        path = f.get("path", "?")
        m = f.get("metrics", {})
        lines.append(f"{path} (+{m.get('lines_added', 0)}/-{m.get('lines_deleted', 0)})")
    summary = f"This change touches {len(files)} file(s): {', '.join(lines)}."

    risks: list[str] = []
    for f in files:
        path = f.get("path", "")
        for issue in f.get("issues", []):
            if issue.get("severity") == "high":
                line = issue.get("line") or "?"
                risks.append(f"{path}:{line} - {issue.get('message', '')}")
    risks = risks[:5] or ["No high-severity issues detected."]
    return summary, risks


async def run_review(
    diff: str,
    language: str = "python",
    repo_url: str | None = None,
    pr_url: str | None = None,
) -> ReviewResponse:
    """Run the full review pipeline on a unified diff.

    Args:
        diff: Raw unified diff string.
        language: Primary language (defaults to python).
        repo_url: Optional GitHub repo URL for context.
        pr_url: Optional GitHub PR URL for context.

    Returns:
        A :class:`ReviewResponse` with per-file reports, ML scores,
        top risks, and a plain-English summary.
    """
    if not diff or not diff.strip():
        # Empty diff: nothing to review yet.
        return ReviewResponse(
            summary="No diff provided or the diff is empty; nothing to review.",
            top_risks=[],
            files=[],
            model_version=model_api.model_version(),
            language=language,
        )

    file_changes = diff_parser.parse_diff(diff)
    reports: list[FileReport] = []
    # Same definition as training: code files touched by this change.
    files_in_change = sum(
        1
        for fc in file_changes
        if not (fc.is_binary or fc.is_deleted_file) and fc.path.endswith(".py")
    )

    for fc in file_changes:
        if fc.is_binary or fc.is_deleted_file:
            continue
        if not fc.path:
            continue

        content = fc.new_content()

        issues, metrics = await run_static_analysis(content, path=fc.path)
        metrics = _apply_diff_metrics(metrics, fc)

        features = feat.extract_features(
            fc, issues, metrics, files_in_change=files_in_change
        )
        bug_proneness = model_api.predict_bug_proneness(features)

        reports.append(
            FileReport(
                path=fc.path,
                bug_proneness=bug_proneness,
                issues=issues,
                metrics=metrics,
            )
        )

    context = _build_review_context(reports, repo_url, pr_url)

    llm = get_llm_client()
    llm_result = llm.generate_summary(context)

    summary = llm_result.summary.strip()
    risks = llm_result.top_risks
    if not summary or summary.lower().startswith("summary unavailable"):
        native_summary, native_risks = _native_summary_from_context(context)
        summary = native_summary
        risks = risks or native_risks

    return ReviewResponse(
        summary=summary,
        top_risks=risks,
        files=reports,
        model_version=model_api.model_version(),
        language=language,
    )


def _apply_diff_metrics(metrics: Metrics, fc: diff_parser.FileChange) -> Metrics:
    """Merge diff-derived sizes into the code-metrics instance."""
    metrics.lines_added = fc.lines_added
    metrics.lines_deleted = fc.lines_deleted
    metrics.hunk_count = fc.hunk_count
    metrics.is_new_file = fc.is_new_file
    return metrics


async def run_review_for_request(request: ReviewRequest) -> ReviewResponse:
    """Resolve a :class:`ReviewRequest` into a diff and run the review.

    Supports three input modes (priority order):
      - ``request.diff``
      - ``request.pr_url``
      - ``request.repo_url`` + ``request.head_commit`` (+ base)
    """
    if request.diff:
        return await run_review(
            request.diff,
            language=request.language,
            repo_url=request.repo_url,
            pr_url=request.pr_url,
        )

    if request.pr_url:
        from app.github import GitHubError, get_github_client

        client = get_github_client()
        try:
            diff = await client.fetch_pr_diff(request.pr_url)
        except GitHubError as exc:
            return ReviewResponse(
                summary=f"Could not fetch PR diff: {exc}",
                top_risks=[],
                files=[],
                model_version=model_api.model_version(),
                language=request.language,
            )
        return await run_review(
            diff,
            language=request.language,
            repo_url=request.repo_url,
            pr_url=request.pr_url,
        )

    if request.repo_url and request.head_commit:
        from app.github import GitHubError, get_github_client

        client = get_github_client()
        try:
            diff = await client.fetch_repo_diff(
                request.repo_url,
                request.base_commit or "main",
                request.head_commit,
            )
        except GitHubError as exc:
            return ReviewResponse(
                summary=f"Could not fetch repo diff: {exc}",
                top_risks=[],
                files=[],
                model_version=model_api.model_version(),
                language=request.language,
            )
        return await run_review(
            diff,
            language=request.language,
            repo_url=request.repo_url,
            pr_url=request.pr_url,
        )

    return ReviewResponse(
        summary="No diff source provided. Give diff, pr_url, or repo_url + head_commit.",
        top_risks=[],
        files=[],
        model_version=model_api.model_version(),
        language=request.language,
    )


def run_review_sync(
    diff: str,
    language: str = "python",
    repo_url: str | None = None,
    pr_url: str | None = None,
) -> Awaitable[ReviewResponse]:
    """Synchronous-friendly wrapper for CLI use (runs asyncio loop itself)."""
    import asyncio

    async def _runner() -> ReviewResponse:
        return await run_review(diff, language, repo_url, pr_url)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_runner())
    return _runner()