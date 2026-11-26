# Intelligent Code Review Assistant

Analyzes GitHub PR diffs, predicts bug-proneness with an ML model, runs
static analysis (security + quality), and summarizes changes in plain English
using an LLM. Exposes a FastAPI service, a CLI, and GitHub webhook
integration. Fully Dockerized for Render / Railway.

## Key features

- **Diff parsing** — structured file/hunk/line model from a raw unified diff.
- **Static analysis** — bandit + pylint + radon plus in-house AST detectors for
  SQL injection, unsafe `yaml.load`, `eval`/`exec`/`os.system`/
  `subprocess(shell=True)`, hardcoded secrets, and unsafe `pickle`/`marshal`.
- **ML bug-proneness** — tuned Random Forest classifier (commit-grouped evaluation) with a
  documented heuristic fallback when no model is trained.
- **LLM summaries** — Groq (chat model set via `GROQ_MODEL`, e.g. `openai/gpt-oss-120b`) with a deterministic offline
  fallback; clean interface for switching to Claude or other providers.
- **API + CLI** — `POST /review` and `python -m review_cli` share `app.service`.
- **GitHub webhook** — auto-comments summaries and inline issues on PRs.
- **Type hints, timeouts, graceful degradation** — the project runs even with
  no model artifacts and no API keys.

## Architecture

```
                +-----------------------------+
                |  CLI: python -m review_cli  |
                +---------+---------+---------+
                          |                     
                          v                     
 +-----------------+   +----------------------------+   +----------------+
 | GitHub webhook  +-->|   app.service.run_review   |-->|   LLM client   |
 | (/webhook)      |   +------+------+------+-------+   | (Groq/Fallback)|
 +-----------------+          |      |      |           +----------------+
                             |      |      |
                             v      v      v
                    +---------+  +------+  +----------------+
                    | diff_  |  | static|  |  app.ml       |
                    | parser |  |_analy |  | (features.py, |
                    +---------+  | sis   |  |  model.py,   |
                                +--------+  |  train.py)   |
                                            +----------------+
                        FastAPI /review + /webhook/github + /health
```

## Project layout

```
intelligent_code_review/
  app/
    main.py              # FastAPI app: /review, /webhook/github, /health, /report/<pr>
    config.py            # Pydantic-settings config from env vars
    github.py            # Async GitHub API client + webhook signature check
    diff_parser.py       # Unified diff -> FileChange objects
    static_analysis.py   # bandit/pylint/radon wrappers + custom AST rules
    llm_summary.py       # LLM interface + Groq client + fallback builder
    service.py           # run_review() shared by API and CLI
    schemas.py           # Pydantic request/response models
    ml/
      features.py        # Feature extraction (diff + code + history)
      model.py           # Load/predict; heuristic fallback
      train.py           # Dataset collection + training script
  cli/                   # python -m review_cli
  scripts/
    collect_dataset.py   # Repo list -> JSONL dataset
  tests/                 # pytest suite
  artifacts/             # model.joblib + feature_config.json (after training)
  .github/workflows/ci.yml
  Dockerfile  render.yaml  railway.json  requirements.txt  .env.example
```

## Local setup

### Non-Docker

Requires Python 3.11+.

```bash
cd intelligent_code_review
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Copy and fill in the env file
cp .env.example .env
```

Run the API:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Run the CLI:

```bash
# raw diff file
python -m review_cli --diff changes.diff

# GitHub PR
python -m review_cli --pr https://github.com/org/repo/pull/42

# repo ref range
python -m review_cli --repo https://github.com/org/repo --base main --head feature-branch

# JSON output
python -m review_cli --pr <url> --json
```

### Docker

```bash
docker build -t intelligent-code-review .
docker run --rm -p 8000:8000 --env-file .env intelligent-code-review
```

Health check: `curl http://localhost:8000/health`

## Training the model (Random Forest)

```bash
# collect from GitHub (cached + resumable in artifacts/raw_commits.jsonl.gz) and train
export GITHUB_TOKEN=ghp_...
python -m app.ml.train --repos fastapi/fastapi,psf/requests,pallets/flask --commits-per-repo 250

# retrain offline from the cached diffs (e.g. after changing features)
python -m app.ml.train --rebuild-features

# retrain from an existing dataset.jsonl
python -m app.ml.train --dataset artifacts/dataset.jsonl
```

**Features (25, diff-only).** Size (lines added/deleted, hunks, new file,
add ratio, files in the change), path (test file, `__init__`, depth),
added-line patterns (`if`, `try/except`, `raise`, `return`, `None` checks,
comments, `def`, imports), deleted-line patterns, structure of the changed
code (decision points, nesting, defs/classes) and security findings from the
custom AST detectors. Every feature is computed from the diff alone, so the
model sees exactly the same inputs at training time and when reviewing a PR.

**Labels.** From the commit subject: `fix`/`bug`/`crash`/`regression`/
`broken`/`wrong`... or a `BUG:` / gitmoji bug tag → `is_buggy=1`. Fixes to
typos, docs, lint, formatting, CI or tests, and reverts, are dropped as
ambiguous. Django's `Fixed #N --` ticket prefix is ignored (it is used for
features too). Everything else → `is_buggy=0`. Merge commits are skipped.

**Training.** `RandomForestClassifier`, tuned by randomized search with
`StratifiedGroupKFold` (grouped by commit, scored by ROC-AUC). The hold-out
test set is also grouped by commit, so files from one commit never leak
between train and test. The flagging threshold is chosen by max-F1 on
out-of-fold training predictions. A leave-one-repo-out check measures how
well the model transfers to unseen projects. The final model is refit on all
rows. Metrics, best parameters and the threshold are stored in
`artifacts/feature_config.json`; plots (confusion matrix, ROC/PR curves,
permutation importance) go to `artifacts/reports/`.

**Limitations.** Commit-message labels are a noisy proxy (SZZ-style): the
model learns "does this change look like a bug fix". Treat scores as a
review-priority signal, not a verdict.

## Deploying

### Render

1. Push this repo to GitHub.
2. In Render, create a **Blueprint** pointing at `render.yaml`.
3. Set these env vars in the service dashboard:
   - `GROQ_API_KEY`, `GITHUB_TOKEN`, `GITHUB_WEBHOOK_SECRET`, `SERVICE_URL`
4. The blueprint uses the Dockerfile and health-checks `/health`.

To train a model on Render, run the training command in a one-off shell
(retain artifacts on the attached disk) or train locally and push
`artifacts/*` to the repo.

### Railway

1. New project -> Deploy from repo -> Railway auto-detects `railway.json`.
2. Add env vars: `GROQ_API_KEY`, `GITHUB_TOKEN`, `GITHUB_WEBHOOK_SECRET`,
   `SERVICE_URL`.
3. Deploy; `railway.json` sets the start command and healthcheck.

## GitHub webhook setup

1. In your repo: **Settings → Webhooks → Add webhook**.
2. Payload URL: `https://<your-domain>/webhook/github` (add `?secret=` optional
   — the secret is read from `GITHUB_WEBHOOK_SECRET` env).
3. Content type: `application/json`.
4. Select **Let me select individual events** and enable **Pull requests**.
5. The service verifies `X-Hub-Signature-256` (HMAC-SHA256) using
   `GITHUB_WEBHOOK_SECRET`.
6. On `pull_request` `opened`/`synchronize`, it fetches the diff, runs the
   review in a background task, posts a summary comment, and up to
   `MAX_INLINE_COMMENTS` (default 5) inline comments on high-severity issues.

Generate a secret:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

## Example API usage

```bash
curl -X POST http://localhost:8000/review \
  -H "Content-Type: application/json" \
  -d '{"diff": $(git diff | jq -Rs .)}'
```

Response:

```json
{
  "summary": "Adds JWT auth middleware and a login endpoint...",
  "top_risks": [
    "app/auth.py:42 - String-formatted SQL detected with user input.",
    "app/auth.py:88 - Hardcoded secret-like value assigned to a variable."
  ],
  "files": [
    {
      "path": "app/auth.py",
      "bug_proneness": 0.78,
      "issues": [
        {
          "type": "sql_injection",
          "severity": "high",
          "line": 42,
          "message": "String-formatted SQL detected with user input.",
          "suggestion": "Use parameterized queries with placeholders."
        }
      ],
      "metrics": {
        "lines_added": 12,
        "lines_deleted": 3,
        "cyclomatic_complexity": 9,
        "churn_30d": 5,
        "risky_api_count": 2
      }
    }
  ],
  "model_version": "v1.0-train"
}
```

Or with a PR URL:

```bash
curl -X POST http://localhost:8000/review \
  -d '{"pr_url": "https://github.com/org/repo/pull/42", "language": "python"}'
```

## Extending to other languages

- Add a static-analysis wrapper that returns `list[Issue]` and register it in
  `app/static_analysis.py` around the same shape as `run_bandit`/`run_pylint`.
- Feature extraction is language-agnostic (diff + complexity + risk signals);
  adjust `compute_code_metrics` if the analyzer produces language-specific
  complexity numbers.
- Set `request.language` / `--language` and the diff parser already skips
  binary files. LLM prompt can be customized per language in
  `GroqClient._build_prompt`.

## Environment variables

See `.env.example` for the full list. Required for full functionality:

| Variable                     | Purpose                                       |
|------------------------------|-----------------------------------------------|
| `GROQ_API_KEY`               | LLM summaries (optional; graceful fallback)   |
| `GITHUB_TOKEN`               | PR diffs, comments, dataset collection        |
| `GITHUB_WEBHOOK_SECRET`      | Webhook signature verification                |
| `SERVICE_URL`                | Public service URL                            |

## Testing

```bash
pytest -v
```

## License

MIT.