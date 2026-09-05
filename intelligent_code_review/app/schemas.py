"""Pydantic models for requests, responses, and internal data shapes.

These schemas are the single source of truth for the API contract shared
between the FastAPI service, the CLI, and the internal review service.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Static analysis issue
# ---------------------------------------------------------------------------
class Issue(BaseModel):
    """A single finding from static analysis or custom rules.

    Examples:
    - type: "sql_injection"
    - type: "hardcoded_secret"
    """

    type: str = Field(description="Machine-readable issue type, e.g. 'sql_injection'.")
    severity: Literal["low", "medium", "high"] = Field(
        description="Severity of the finding."
    )
    line: Optional[int] = Field(default=None, description="Source line, if known.")
    message: str = Field(description="Human-readable description of the issue.")
    suggestion: Optional[str] = Field(
        default=None, description="Recommended fix, when available."
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "type": "sql_injection",
                    "severity": "high",
                    "line": 42,
                    "message": "String-formatted SQL detected with user input.",
                    "suggestion": "Use parameterized queries with placeholders.",
                }
            ]
        }
    }


# ---------------------------------------------------------------------------
# Metrics per file
# ---------------------------------------------------------------------------
class Metrics(BaseModel):
    """Aggregated metrics for a single changed file."""

    lines_added: int = 0
    lines_deleted: int = 0
    hunk_count: int = 0
    is_new_file: bool = False
    cyclomatic_complexity: Optional[int] = None
    maintainability_index: Optional[float] = None
    sloc: Optional[int] = None
    num_functions: Optional[int] = None
    num_classes: Optional[int] = None
    num_imports: Optional[int] = None
    nesting_depth: int = 0
    risky_api_count: int = 0
    churn_30d: int = 0
    churn_90d: int = 0
    num_authors_30d: int = 0
    bug_count_6m: int = 0

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "lines_added": 12,
                    "lines_deleted": 3,
                    "cyclomatic_complexity": 9,
                    "churn_30d": 5,
                    "risky_api_count": 2,
                }
            ]
        }
    }


# ---------------------------------------------------------------------------
# Per-file report
# ---------------------------------------------------------------------------
class FileReport(BaseModel):
    """Full report for a single changed file: score, issues, and metrics."""

    path: str
    bug_proneness: float = Field(
        description="Predicted probability in [0, 1] that the change introduces a bug."
    )
    issues: list[Issue] = Field(default_factory=list)
    metrics: Metrics = Field(default_factory=Metrics)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "path": "app/auth.py",
                    "bug_proneness": 0.78,
                    "issues": [
                        {
                            "type": "sql_injection",
                            "severity": "high",
                            "line": 42,
                            "message": "String-formatted SQL detected with user input.",
                            "suggestion": "Use parameterized queries with placeholders.",
                        }
                    ],
                    "metrics": {
                        "lines_added": 12,
                        "lines_deleted": 3,
                        "cyclomatic_complexity": 9,
                        "churn_30d": 5,
                        "risky_api_count": 2,
                    },
                }
            ]
        }
    }


# ---------------------------------------------------------------------------
# Request / Response
# ---------------------------------------------------------------------------
class ReviewRequest(BaseModel):
    """Inbound review request.

    At least one source of a diff must be present. Priority order:
       1. `diff` (raw unified diff string)
       2. `pr_url` (GitHub pull request URL)
       3. `repo_url` + `base_commit` + `head_commit`
    """

    diff: Optional[str] = Field(
        default=None, description="Raw unified diff string, if provided directly."
    )
    pr_url: Optional[str] = Field(
        default=None, description="GitHub pull request URL, e.g. .../pull/42."
    )
    repo_url: Optional[str] = Field(
        default=None, description="GitHub repository URL, e.g. https://github.com/org/repo."
    )
    base_commit: Optional[str] = Field(
        default="main", description="Base ref or SHA when repo_url is used."
    )
    head_commit: Optional[str] = Field(
        default=None, description="Head ref or SHA when repo_url is used."
    )
    language: str = Field(
        default="python", description="Primary language of the changed code."
    )

    def has_any_source(self) -> bool:
        """True if at least one diff source is fully specified."""
        if self.diff:
            return True
        if self.pr_url:
            return True
        return bool(self.repo_url and self.head_commit)


class ReviewResponse(BaseModel):
    """Outbound review result."""

    summary: str = Field(description="Plain-English summary of the change.")
    top_risks: list[str] = Field(default_factory=list)
    files: list[FileReport] = Field(default_factory=list)
    model_version: str = Field(description="Version of the model used.")
    language: str = Field(default="python")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "summary": "Adds JWT auth middleware and a login endpoint.",
                    "top_risks": [
                        "app/auth.py:42 - possible SQL injection in login query",
                        "app/auth.py:88 - hardcoded secret used as JWT key",
                    ],
                    "files": [],
                    "model_version": "v1.0-heuristic",
                    "language": "python",
                }
            ]
        }
    }


# ---------------------------------------------------------------------------
# Webhook
# ---------------------------------------------------------------------------
class WebhookPayload(BaseModel):
    """Decoded GitHub webhook payload (partial)."""

    action: Optional[str] = None
    number: Optional[int] = None
    pull_request: Optional[dict[str, Any]] = None
    repository: Optional[dict[str, Any]] = None

    @property
    def pr_url(self) -> Optional[str]:
        """Extract the PR URL from the payload."""
        if self.pull_request:
            url = self.pull_request.get("url")
            html_url = self.pull_request.get("html_url")
            return url or html_url
        return None


class SuggestedFix(BaseModel):
    """A suggested fix produced by the LLM."""

    file: str
    line: Optional[int] = None
    fix: str


class LLMSummary(BaseModel):
    """Structured LLM output for a review."""

    summary: str
    top_risks: list[str] = Field(default_factory=list)
    suggested_fixes: list[SuggestedFix] = Field(default_factory=list)