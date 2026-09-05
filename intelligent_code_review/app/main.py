"""FastAPI application for the Intelligent Code Review Assistant.

Endpoints
---------
* ``GET  /health``           - health probe + model status
* ``POST /review``           - run a review from a diff / PR / repo range
* ``POST /webhook/github``   - GitHub webhook (pull_request events)
* ``GET  /report/{pr_id}``   - last review result for a PR (in-memory)
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from app import __version__
from app.config import settings
from app.github import GitHubError, get_github_client
from app.ml import model as model_api
from app.schemas import ReviewRequest, ReviewResponse
from app.service import run_review_for_request

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Intelligent Code Review Assistant",
    description="Analyzes GitHub PR diffs, predicts bug-proneness, flags "
    "static-analysis issues, and summarizes changes in plain English.",
    version=__version__,
)

# In-memory store of review results keyed by PR number/full id. A real
# deployment could swap this for Redis or a database.
reviews_store: dict[str, ReviewResponse] = {}


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.get("/health", tags=["ops"])
async def health() -> dict:
    info = model_api.model_info()
    return {
        "status": "ok",
        "model_loaded": info["model_loaded"],
        "model_version": info["model_version"],
        "service": "intelligent-code-review",
        "version": __version__,
    }


# ---------------------------------------------------------------------------
# Review (user-facing)
# ---------------------------------------------------------------------------
@app.post("/review", response_model=ReviewResponse, tags=["review"])
async def review(request: ReviewRequest) -> ReviewResponse:
    """Run a code review.

    Provide **either** a raw ``diff``, a ``pr_url``, or a ``repo_url`` plus
    ``base_commit``/``head_commit``. All other fields are optional.
    """
    if not request.has_any_source():
        raise HTTPException(
            status_code=422,
            detail="Provide at least one of: diff, pr_url, or repo_url + head_commit.",
        )

    t0 = time.perf_counter()
    result = await run_review_for_request(request)
    logger.info("Review completed in %.2fs for %d file(s)",
                time.perf_counter() - t0, len(result.files))

    if request.pr_url:
        pr_id = _pr_store_key(request.pr_url)
        reviews_store[pr_id] = result

    return result


@app.get("/report/{pr_id}", tags=["review"])
async def report(pr_id: str) -> JSONResponse:
    """Return the last review result for a PR (in-memory, optional feature)."""
    result = reviews_store.get(pr_id)
    if result is None:
        raise HTTPException(status_code=404, detail="No review stored for this PR id.")
    return JSONResponse(content=result.model_dump())


@app.get("/report/{pr_id}/html", response_class=HTMLResponse, tags=["review"])
async def report_html(pr_id: str) -> str:
    """Simple human-readable HTML version of a stored review."""
    result = reviews_store.get(pr_id)
    if result is None:
        raise HTTPException(status_code=404, detail="No review stored for this PR id.")
    rows = []
    for f in result.files:
        issues = "".join(
            f"<li>{i['type']} ({i['severity']}): {i['message']}</li>"
            for i in f.issues
        )
        rows.append(
            f"<tr><td>{f.path}</td><td>{f.bug_proneness}</td>"
            f"<td><ul>{issues or '<li>No issues</li>'}</ul></td></tr>"
        )
    risks = "".join(f"<li>{r}</li>" for r in result.top_risks)
    return f"""<!doctype html><html><head><title>Review #{pr_id}</title></head>
<body><h1>Review #{pr_id}</h1>
<p><strong>Summary:</strong> {result.summary}</p>
<h2>Top risks</h2><ul>{risks or ""}</ul>
<h2>Files</h2>
<table border="1" cellpadding="6">
<tr><th>Path</th><th>Bug proneness</th><th>Issues</th></tr>
{''.join(rows)}
</table>
<p><em>Model: {result.model_version}</em></p></body></html>"""


# ---------------------------------------------------------------------------
# Webhook (GitHub)
# ---------------------------------------------------------------------------
@app.post("/webhook/github", tags=["webhook"])
async def webhook_github(
    request: Request,
    background_tasks: BackgroundTasks,
    x_hub_signature_256: Optional[str] = Header(default=None),
    x_github_event: Optional[str] = Header(default=None),
) -> dict:
    """GitHub webhook receiver for ``pull_request`` events.

    Verifies the HMAC-SHA256 signature, then schedules the full review as a
    background task so we answer GitHub within 5 seconds.
    """
    body = await request.body()

    valid = await get_github_client().verify_webhook_signature(
        body, x_hub_signature_256 or ""
    )
    if not valid:
        logger.warning("Rejected webhook with invalid signature.")
        raise HTTPException(status_code=403, detail="Invalid webhook signature.")

    event = x_github_event or ""

    try:
        import json

        payload = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Malformed webhook payload.")

    action = payload.get("action", "")
    if event != "pull_request" or action not in {"opened", "synchronize"}:
        # Acknowledge immediately; GitHub ignores non-matching events.
        return {"received": True, "processing": False, "action": action}

    pr = payload.get("pull_request") or {}
    pr_url = pr.get("html_url") or pr.get("url")
    if not pr_url:
        return {"received": True, "processing": False, "action": action,
                "error": "no pr_url"}

    repo_url = (payload.get("repository") or {}).get("html_url")

    # Run the (potentially slow) review off the request path.
    background_tasks.add_task(
        _handle_pr_event, pr_url, repo_url, payload.get("number")
    )

    return {
        "received": True,
        "processing": True,
        "action": action,
        "pr": pr_url,
    }


async def _handle_pr_event(pr_url: str, repo_url: str | None, pr_number: int | None) -> None:
    """Background task: review the PR and post the summary comment."""
    pr_id = _pr_store_key(pr_url)
    client = get_github_client()
    try:
        diff = await client.fetch_pr_diff(pr_url)
        result = await run_review_for_request(
            ReviewRequest(diff=diff, pr_url=pr_url, repo_url=repo_url)
        )

        reviews_store[pr_id] = result

        comment = _format_summary_comment(result)
        try:
            await client.post_pr_comment(pr_url, comment)
        except GitHubError as exc:
            logger.warning("Could not post PR comment: %s", exc)

        await _post_inline_comments(client, result, pr_url)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Background PR review failed: %s", exc)


async def _post_inline_comments(client, result: ReviewResponse, pr_url: str) -> None:
    """Post up to ``settings.MAX_INLINE_COMMENTS`` inline comments on high-severity issues."""
    try:
        head_sha = await client.get_pr_head_sha(pr_url)
    except (GitHubError, ValueError) as exc:
        logger.info("Skipping inline comments: %s", exc)
        return

    posted = 0
    for file_report in result.files:
        for issue in file_report.issues:
            if posted >= settings.MAX_INLINE_COMMENTS:
                return
            if issue.severity != "high" or not issue.line:
                continue
            try:
                await client.post_inline_comment(
                    pr_url,
                    commit_sha=head_sha,
                    path=file_report.path,
                    line=issue.line,
                    body=f"**{issue.type}** ({issue.severity}): {issue.message}"
                    + (f"\n\n> Suggestion: {issue.suggestion}" if issue.suggestion else ""),
                )
                posted += 1
            except GitHubError as exc:
                logger.warning("Inline comment failed: %s", exc)


def _format_summary_comment(result: ReviewResponse) -> str:
    """Render the PR summary comment from a ReviewResponse."""
    lines = [
        "## 🤖 Intelligent Code Review",
        "",
        result.summary,
        "",
        "### **Top risks**",
        "",
    ]
    if result.top_risks:
        lines.extend(f"- {risk}" for risk in result.top_risks)
    else:
        lines.append("- No high-level risks flagged.")

    lines.append("")
    lines.append("### Per-file bug-proneness")
    lines.append("")
    if result.files:
        lines.extend(
            f"- **{f.path}**: {f.bug_proneness:.2f} "
            f"(+{f.metrics.lines_added}/-{f.metrics.lines_deleted}, "
            f"{len(f.issues)} issue(s))"
            for f in result.files
        )
    else:
        lines.append("- No files to report.")

    lines.append("")
    lines.append(f"_Model: {result.model_version} — generated by the Intelligent "
                 "Code Review Assistant._")
    return "\n".join(lines)


def _pr_store_key(pr_url: str) -> str:
    """Normalize a PR URL into a store key."""
    try:
        from app.github import parse_pr_url

        info = parse_pr_url(pr_url)
        return f"{info.full_name}/pull/{info.number}"
    except ValueError:
        return pr_url


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse, tags=["ops"])
async def root() -> str:
    return (
        "<html><body><h1>Intelligent Code Review Assistant</h1>"
        f"<p>Version {__version__}.</p>"
        '<p>Try <code>GET /health</code> or <code>POST /review</code>.</p>'
        "</body></html>"
    )