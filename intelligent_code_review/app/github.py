"""GitHub API integration (async).

Functions here talk to https://api.github.com using an httpx.AsyncClient and
the configured ``GITHUB_TOKEN``. Every call uses a timeout; failures raise
:class:`GitHubError` so callers (webhook / review service) can degrade
gracefully.
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

PR_PATTERN = re.compile(
    r"https?://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/pull/(?P<number>\d+)"
)
REPO_PATTERN = re.compile(r"https?://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)")


class GitHubError(Exception):
    """Raised when a GitHub API interaction fails."""


@dataclass
class PrInfo:
    """Parsed identity of a GitHub pull request."""

    owner: str
    repo: str
    number: int
    url: str

    @property
    def api_url(self) -> str:
        return f"{settings.GITHUB_API_BASE}/repos/{self.owner}/{self.repo}/pulls/{self.number}"

    @property
    def diff_url(self) -> str:
        return self.api_url

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"


def parse_pr_url(pr_url: str) -> PrInfo:
    """Extract owner/repo/number from a PR URL."""
    match = PR_PATTERN.search(pr_url)
    if not match:
        # Accept api.github.com style too.
        api_match = re.search(
            r"repos/(?P<owner>[^/]+)/(?P<repo>[^/]+)/pulls/(?P<number>\d+)", pr_url
        )
        match = api_match
    if not match:
        raise ValueError(f"Invalid pull request URL: {pr_url}")
    return PrInfo(
        owner=match.group("owner"),
        repo=match.group("repo"),
        number=int(match.group("number")),
        url=pr_url,
    )


def parse_repo_url(repo_url: str) -> tuple[str, str]:
    """Extract (owner, repo) from a repository URL."""
    match = REPO_PATTERN.search(repo_url)
    if not match:
        raise ValueError(f"Invalid repository URL: {repo_url}")
    repo = match.group("repo")
    if repo.endswith(".git"):
        repo = repo[:-4]
    return match.group("owner"), repo


class GitHubClient:
    """Async wrapper around the GitHub REST API."""

    def __init__(self, token: str | None = None) -> None:
        self.token = token or settings.GITHUB_TOKEN
        self.base_url = settings.GITHUB_API_BASE
        self.timeout = settings.GITHUB_REQUEST_TIMEOUT
        self._headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            self._headers["Authorization"] = f"Bearer {self.token}"

    async def _get(self, url: str, params: dict | None = None) -> Any:
        async with httpx.AsyncClient(
            timeout=self.timeout, headers=self._headers
        ) as client:
            resp = await client.get(url, params=params)
        if resp.status_code >= 400:
            raise GitHubError(
                f"GET {url} failed: {resp.status_code} {resp.text[:200]}"
            )
        return resp.json() if resp.content else {}

    async def _post(self, url: str, payload: dict) -> Any:
        async with httpx.AsyncClient(
            timeout=self.timeout, headers=self._headers
        ) as client:
            resp = await client.post(url, json=payload)
        if resp.status_code >= 400:
            raise GitHubError(
                f"POST {url} failed: {resp.status_code} {resp.text[:200]}"
            )
        return resp.json() if resp.content else {}

    # ------------------------------------------------------------------
    async def fetch_pr_info(self, pr_url: str) -> PrInfo:
        info = parse_pr_url(pr_url)
        data = await self._get(info.api_url)
        info.url = data.get("html_url", info.url)
        return info

    async def fetch_pr_diff(self, pr_url: str) -> str:
        """Return the raw unified diff for a pull request."""
        info = parse_pr_url(pr_url)
        async with httpx.AsyncClient(
            timeout=self.timeout, headers=self._headers
        ) as client:
            resp = await client.get(
                info.api_url, headers={**self._headers, "Accept": "application/vnd.github.v3.diff"}
            )
        if resp.status_code >= 400:
            raise GitHubError(
                f"Fetching diff for PR {info.number} failed: "
                f"{resp.status_code} {resp.text[:200]}"
            )
        return resp.text

    async def fetch_repo_diff(self, repo_url: str, base: str, head: str) -> str:
        """Return the unified diff between two refs using the compare API.

        When ``base == head`` (e.g. a fresh repo with a single commit) we
        fall back to the commit-diff endpoint, which yields the commit's own
        diff (for the root commit that is the whole repository).
        """
        owner, repo = parse_repo_url(repo_url)
        if str(base).strip().lower() == str(head).strip().lower():
            url = f"{self.base_url}/repos/{owner}/{repo}/commits/{head}"
            async with httpx.AsyncClient(
                timeout=self.timeout, headers=self._headers
            ) as client:
                resp = await client.get(
                    url,
                    headers={**self._headers, "Accept": "application/vnd.github.v3.diff"},
                )
            if resp.status_code >= 400:
                raise GitHubError(
                    f"Fetching commit diff for {head} failed: "
                    f"{resp.status_code} {resp.text[:200]}"
                )
            return resp.text

        url = f"{self.base_url}/repos/{owner}/{repo}/compare/{base}...{head}"
        data = await self._get(url)
        # The compare endpoint gives structured data; reconstruct a diff-like text
        # when the patch field is absent (large diffs returned without patch).
        chunks: list[str] = []
        for file_change in data.get("files", []):
            patch = file_change.get("patch")
            if patch:
                chunks.append(f"diff --git a/{file_change['filename']} b/{file_change['filename']}")
                chunks.append(patch)
        if chunks:
            return "\n".join(chunks)
        return ""

    async def post_pr_comment(self, pr_url: str, body: str) -> dict:
        """Post an issue-style comment to the PR conversation."""
        info = parse_pr_url(pr_url)
        url = f"{settings.GITHUB_API_BASE}/repos/{info.owner}/{info.repo}/issues/{info.number}/comments"
        return await self._post(url, {"body": body})

    async def post_inline_comment(
        self,
        pr_url: str,
        commit_sha: str,
        path: str,
        line: int,
        body: str,
        side: str = "RIGHT",
    ) -> dict:
        """Post a review (inline) comment on a specific new-side line."""
        info = parse_pr_url(pr_url)
        url = f"{settings.GITHUB_API_BASE}/repos/{info.owner}/{info.repo}/pulls/{info.number}/comments"
        payload = {
            "commit_id": commit_sha,
            "path": path,
            "line": int(line),
            "side": side,
            "body": body,
        }
        return await self._post(url, payload)

    async def get_pr_head_sha(self, pr_url: str) -> str:
        """Return the latest head SHA of a PR (for inline comments)."""
        info = await self.fetch_pr_info(pr_url)
        data = await self._get(info.api_url)
        return data["head"]["sha"]

    async def get_commit_details(self, pr_url: str) -> dict:
        """Return base/head info for the PR."""
        info = parse_pr_url(pr_url)
        data = await self._get(info.api_url)
        return {
            "base_ref": data.get("base", {}).get("ref"),
            "base_sha": data.get("base", {}).get("sha"),
            "head_ref": data.get("head", {}).get("ref"),
            "head_sha": data.get("head", {}).get("sha"),
            "title": data.get("title", ""),
        }

    @staticmethod
    async def verify_webhook_signature(
        body: bytes, signature_header: str, secret: str | None = None
    ) -> bool:
        """Verify an ``X-Hub-Signature-256`` HMAC-SHA256 signature.

        ``signature_header`` should be the raw header value, e.g.
        ``sha256=<hex>``. Always compares in constant time.
        """
        import hashlib
        import hmac

        secret = secret or settings.GITHUB_WEBHOOK_SECRET
        if not secret:
            return False
        if not signature_header:
            return False
        expected_sig = f"sha256={hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()}"
        return hmac.compare_digest(expected_sig, signature_header)


_default_client: GitHubClient | None = None


def get_github_client() -> GitHubClient:
    """Return a cached GitHub client instance."""
    global _default_client
    if _default_client is None:
        _default_client = GitHubClient()
    return _default_client