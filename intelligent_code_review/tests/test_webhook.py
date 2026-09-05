"""Tests for GitHub webhook signature verification and event filtering."""

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from app.github import GitHubClient
from app.main import app

SECRET = "test-webhook-secret"


def _sign(body: bytes, secret: str = SECRET) -> str:
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _pr_payload(action: str = "opened") -> dict:
    return {
        "action": action,
        "number": 42,
        "pull_request": {
            "url": "https://api.github.com/repos/org/repo/pulls/42",
            "html_url": "https://github.com/org/repo/pull/42",
            "head": {"sha": "abc123"},
        },
        "repository": {"html_url": "https://github.com/org/repo"},
    }


async def test_valid_signature() -> None:
    body = json.dumps(_pr_payload()).encode()
    header = _sign(body)
    ok = await GitHubClient.verify_webhook_signature(body, header, SECRET)
    assert ok is True


async def test_invalid_signature() -> None:
    body = json.dumps(_pr_payload()).encode()
    header = _sign(b"tampered", SECRET)
    ok = await GitHubClient.verify_webhook_signature(body, header, SECRET)
    assert ok is False


async def test_missing_signature_rejected() -> None:
    body = json.dumps(_pr_payload()).encode()
    ok = await GitHubClient.verify_webhook_signature(body, "", SECRET)
    assert ok is False


async def test_wrong_secret_rejected() -> None:
    body = json.dumps(_pr_payload()).encode()
    header = _sign(body, "other-secret")
    ok = await GitHubClient.verify_webhook_signature(body, header, SECRET)
    assert ok is False


def test_webhook_invalid_signature_403(monkeypatch) -> None:
    monkeypatch.setattr("app.config.settings.GITHUB_WEBHOOK_SECRET", SECRET)
    client = TestClient(app)
    resp = client.post(
        "/webhook/github",
        content=json.dumps(_pr_payload()),
        headers={"X-GitHub-Event": "pull_request"},
    )
    assert resp.status_code == 403


def test_webhook_non_pull_request_event_ack(monkeypatch) -> None:
    monkeypatch.setattr("app.config.settings.GITHUB_WEBHOOK_SECRET", SECRET)
    client = TestClient(app)
    body = json.dumps({"zen": "hi"})
    resp = client.post(
        "/webhook/github",
        content=body,
        headers={
            "X-GitHub-Event": "ping",
            "X-Hub-Signature-256": _sign(body.encode()),
        },
    )
    assert resp.status_code == 200
    assert resp.json()["processing"] is False


def test_webhook_pull_request_opened_ack(monkeypatch) -> None:
    monkeypatch.setattr("app.config.settings.GITHUB_WEBHOOK_SECRET", SECRET)
    client = TestClient(app)
    body = json.dumps(_pr_payload("opened"))
    resp = client.post(
        "/webhook/github",
        content=body,
        headers={
            "X-GitHub-Event": "pull_request",
            "X-Hub-Signature-256": _sign(body.encode()),
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["processing"] is True
    assert payload["action"] == "opened"


def test_health_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data


def test_review_requires_source() -> None:
    client = TestClient(app)
    resp = client.post("/review", json={"language": "python"})
    assert resp.status_code == 422


def test_review_with_raw_diff() -> None:
    client = TestClient(app)
    diff = """diff --git a/app/x.py b/app/x.py
--- a/app/x.py
+++ b/app/x.py
@@ -0,0 +1,4 @@
+import logging
+
+def f():
+    logger.info("hi")
"""
    resp = client.post("/review", json={"diff": diff})
    assert resp.status_code == 200
    data = resp.json()
    assert data["summary"]
    assert isinstance(data["files"], list)