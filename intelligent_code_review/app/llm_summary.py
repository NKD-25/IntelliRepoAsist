"""LLM-driven plain-English summaries.

Design
------
An abstract :class:`LlmClient` exposes :meth:`generate_summary`. Two
implementations ship:

* :class:`GroqClient` — talks to Groq's OpenAI-compatible endpoint using
  ``GROQ_API_KEY``. This is the default.
* :class:`FallbackClient` — always used when no key is configured; returns a
  deterministic summary built from the analyzer output so the service never
  hard-fails.

Switching providers
-------------------
To add Claude (or any other provider), subclass :class:`LlmClient` and return
it from :func:`get_llm_client`. An Anthropic example is sketched near the
bottom of this file.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any

import httpx

from app.config import settings
from app.schemas import LLMSummary

logger = logging.getLogger(__name__)

# Default chat model. Historically "llama-3.3-70b-versatile" (renamed/
# removed by Groq); currently mapped to a strong, widely available model.
# Check the live list: GET https://api.groq.com/openai/v1/models
DEFAULT_MODEL = "openai/gpt-oss-120b"


class LlmClient(ABC):
    """Interface every LLM backend must satisfy."""

    @abstractmethod
    def generate_summary(self, context: dict[str, Any]) -> LLMSummary:
        """Produce a structured summary for the given review context."""
        raise NotImplementedError


class FallbackClient(LlmClient):
    """Deterministic summaries used when no LLM key is configured."""

    def generate_summary(self, context: dict[str, Any]) -> LLMSummary:
        summary = context.get("summary")
        risks = context.get("top_risks") or _build_native_risks(context)
        if not summary:
            summary = _build_native_summary(context)
        return LLMSummary(summary=summary, top_risks=risks)


class GroqClient(LlmClient):
    """LLM client for Groq (configurable model, defaults to the current
    best general chat model on Groq; see DEFAULT_MODEL).

    Uses the OpenAI-compatible ``/chat/completions`` endpoint.
    """

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = "https://api.groq.com/openai/v1/chat/completions"
        self.timeout = settings.LLM_TIMEOUT_SECONDS

    def generate_summary(self, context: dict[str, Any]) -> LLMSummary:
        if not self.api_key:
            return FallbackClient().generate_summary(context)

        prompt = self._build_prompt(context)
        try:
            response = httpx.post(
                self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a Python code review assistant for senior "
                                "engineers. You analyze pull request diffs and answer "
                                "with a JSON object only."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                    "response_format": {"type": "json_object"},
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except Exception as exc:
            logger.warning("LLM request failed: %s", exc)
            return FallbackClient().generate_summary(context)

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            logger.warning("Could not parse LLM response: %s", exc)
            return FallbackClient().generate_summary(context)

        return LLMSummary(
            summary=str(parsed.get("summary", "No summary provided.")),
            top_risks=[str(r) for r in parsed.get("top_risks", [])],
            suggested_fixes=[
                {"file": str(f.get("file")), "line": f.get("line"), "fix": str(f.get("fix"))}
                for f in parsed.get("suggested_fixes", [])
            ],
        )

    @staticmethod
    def _build_prompt(context: dict[str, Any]) -> str:
        repo_url = context.get("repo_url", "")
        pr_url = context.get("pr_url", "")

        file_lines: list[str] = []
        for f in context.get("files", []):
            file_lines.append(
                {
                    "path": f.get("path"),
                    "bug_proneness": f.get("bug_proneness"),
                    "issues": f.get("issues", []),
                    "metrics": f.get("metrics", {}),
                }
            )

        top_files = context.get("top_risky_files", [])

        return (
            "You are reviewing a GitHub pull request.\n"
            f"repository: {repo_url}\n"
            f"pr_url: {pr_url}\n\n"
            "Changed files (with bug-proneness scores and findings):\n"
            f"{json.dumps(file_lines, indent=2)}\n\n"
            "Top risky files (most likely to contain bugs):\n"
            f"{json.dumps(top_files, indent=2)}\n\n"
            "Respond with a single JSON object with exactly these keys:\n"
            '  "summary": a 3-6 sentence plain-English summary for a senior '
            "engineer describing what changed and any concerns,\n"
            '  "top_risks": 3-5 strings formatted like "path:line - risk"\n,'
            '  "suggested_fixes": up to 2 objects '
            '{"file": "...", "line": 123, "fix": "..."} for the highest '
            "severity issue.\n"
            "Return ONLY the JSON object, no commentary."
        )


# ---------------------------------------------------------------------------
# Native fallback summary builder (used when LLM is not configured)
# ---------------------------------------------------------------------------
def _build_native_risks(context: dict[str, Any]) -> list[str]:
    """Create readable risk bullets from analyzer output (no LLM needed)."""
    risks: list[str] = []
    for f in context.get("files", []):
        path = f.get("path", "")
        for issue in f.get("issues", []) or []:
            if issue.get("severity") == "high":
                line = issue.get("line") or "?"
                risks.append(f"{path}:{line} - {issue.get('message', '')}")
    return risks[:5]


def _build_native_summary(context: dict[str, Any]) -> str:
    files = context.get("files", [])
    if not files:
        return "No changed files to summarize."
    parts = [
        f"{f.get('path', '?')} (+{f.get('metrics', {}).get('lines_added', 0)}"
        f"/-{f.get('metrics', {}).get('lines_deleted', 0)})"
        for f in files
    ]
    return (
        f"This change touches {len(files)} file(s): {', '.join(parts)}. "
        "Static analysis flagged potential issues in some files; review the "
        "top risks below. Configure GROQ_API_KEY for a full LLM summary."
    )


def get_llm_client() -> LlmClient:
    """Return the active LLM client based on environment configuration.

    To switch providers, add e.g.::

        class AnthropicClient(LlmClient): ...

        if os.getenv("ANTHROPIC_API_KEY"):
            return AnthropicClient(...)
    """
    if settings.llm_enabled:
        return GroqClient(
            api_key=settings.GROQ_API_KEY,
            model=settings.GROQ_MODEL or DEFAULT_MODEL,
        )
    logger.info("GROQ_API_KEY not set; using deterministic fallback summaries.")
    return FallbackClient()