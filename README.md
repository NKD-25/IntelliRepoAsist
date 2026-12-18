<div align="center">

# 🔍 IntelliRepoAsist

### AI-Powered Intelligent Code Review Assistant for GitHub Pull Requests

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

*Reads a PR diff, finds security and quality issues, predicts which files are most likely to contain bugs, and summarizes the change in plain English.*

</div>

---

## 📌 Overview

Reviewing pull requests takes time, and the riskiest changes don't always stand out. **IntelliRepoAsist** combines three things:

| Layer | What it does |
|---|---|
| 🛡️ **Static analysis** | Bandit, Pylint, Radon and custom AST detectors flag security and code-quality issues |
| 🤖 **Machine learning** | A tuned Random Forest model gives each changed file a **bug-proneness score** |
| 💬 **LLM summary** | A Groq-hosted LLM writes a short, readable review of the PR |

You can use it from a **REST API**, a **CLI**, or a **GitHub webhook** that comments on PRs automatically.

## ✨ Key Features

- **Diff parsing**: turns a raw unified diff into structured files, hunks and lines
- **Security detection**: finds SQL injection, hardcoded secrets, unsafe `eval`/`exec`/`os.system`, `subprocess(shell=True)`, unsafe `yaml.load` and `pickle`
- **Bug-proneness prediction**: Random Forest trained on real commits from 15 open-source repos
- **Plain-English summaries**: Groq LLM, with an offline summary when no API key is set
- **GitHub integration**: HMAC-verified webhook posts a summary comment plus inline comments on high-severity issues
- **Graceful degradation**: still works with no trained model and no API keys (uses heuristic and offline fallbacks)
- **Deploy anywhere**: Dockerized, with ready configs for Render and Railway

## 🏗️ Architecture

```
            ┌──────────────────────────┐
            │  CLI: python -m review_cli│
            └────────────┬─────────────┘
                         ▼
┌────────────────┐   ┌──────────────────────────┐   ┌────────────────┐
│ GitHub webhook │──▶│  app.service.run_review  │──▶│  LLM summary   │
│ /webhook/github│   └───┬──────────┬────────┬──┘   │ (Groq/offline) │
└────────────────┘       ▼          ▼        ▼      └────────────────┘
                   ┌─────────┐ ┌─────────┐ ┌──────────────┐
                   │  Diff   │ │ Static  │ │  ML model    │
                   │ parser  │ │analysis │ │ (Random      │
                   └─────────┘ └─────────┘ │  Forest)     │
                                           └──────────────┘
              FastAPI: /review · /webhook/github · /health
```

## 🧠 Machine Learning Model

| | |
|---|---|
| **Algorithm** | `RandomForestClassifier` (800 trees, max depth 8, balanced class weights) |
| **Dataset** | 4,425 file changes · 1,699 commits · 15 repositories |
| **Repos** | Django, FastAPI, Flask, pandas, scikit-learn, requests, pip, mypy, pydantic, matplotlib, and more |
| **Features** | 25 diff-only features: change size, file path, added/deleted line patterns, nesting and complexity, security findings |
| **Labels** | Taken from commit messages (`fix`, `bug`, `crash`, `regression`, …) → buggy; typo/docs/lint/CI fixes dropped as ambiguous |
| **Validation** | `StratifiedGroupKFold` grouped by commit, so there is no leakage between train and test |

### Results

| Metric | Score |
|---|---|
| ROC-AUC (test) | **0.75** |
| Recall (buggy) | **0.68** |
| PR-AUC | 0.53 |
| Leave-one-repo-out ROC-AUC (mean) | **0.71** |

<p align="center">
  <img src="intelligent_code_review/artifacts/reports/roc_pr_curves.png" width="48%" alt="ROC and PR curves"/>
  <img src="intelligent_code_review/artifacts/reports/confusion_matrix.png" width="40%" alt="Confusion matrix"/>
</p>

> ⚠️ Labels come from commit messages, so they're a noisy proxy for real bugs. Treat scores as a **review-priority signal**, not a verdict.

## 🚀 Getting Started

### 1. Clone and install

```bash
git clone https://github.com/NKD-25/IntelliRepoAsist.git
cd IntelliRepoAsist/intelligent_code_review
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then add your keys
```

### 2. Environment variables

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | LLM summaries (optional, offline fallback otherwise) |
| `GROQ_MODEL` | Groq model name, e.g. `openai/gpt-oss-120b` |
| `GITHUB_TOKEN` | Fetch PR diffs, post comments, collect training data |
| `GITHUB_WEBHOOK_SECRET` | Verify incoming webhook signatures |

### 3. Run

**API server**
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**CLI**
```bash
python -m review_cli --diff sample.diff
python -m review_cli --pr https://github.com/org/repo/pull/42
python -m review_cli --repo https://github.com/org/repo --base main --head feature
```

**Docker**
```bash
docker build -t intellirepoasist .
docker run --rm -p 8000:8000 --env-file .env intellirepoasist
```

## 📡 API Example

```bash
curl -X POST http://localhost:8000/review \
  -H "Content-Type: application/json" \
  -d '{"pr_url": "https://github.com/org/repo/pull/42"}'
```

```json
{
  "summary": "Adds JWT auth middleware and a login endpoint...",
  "top_risks": ["app/auth.py:42 - String-formatted SQL detected with user input."],
  "files": [{
    "path": "app/auth.py",
    "bug_proneness": 0.78,
    "issues": [{
      "type": "sql_injection",
      "severity": "high",
      "line": 42,
      "suggestion": "Use parameterized queries with placeholders."
    }]
  }]
}
```

## 🔗 GitHub Webhook

1. Repo **Settings → Webhooks → Add webhook**
2. Payload URL: `https://<your-domain>/webhook/github`, content type `application/json`
3. Secret: the same value as `GITHUB_WEBHOOK_SECRET`
4. Events: **Pull requests**

On every opened or updated PR, the bot posts a summary comment and up to 5 inline comments on high-severity issues.

## 🔁 Retrain the Model

```bash
export GITHUB_TOKEN=ghp_...
python -m app.ml.train --repos fastapi/fastapi,psf/requests,pallets/flask --commits-per-repo 250
python -m app.ml.train --rebuild-features      # retrain from cached diffs
```

Metrics are saved to `artifacts/feature_config.json`, and plots go to `artifacts/reports/`.

## 📁 Project Structure

```
IntelliRepoAsist/
├── intelligent_code_review/
│   ├── app/
│   │   ├── main.py              # FastAPI routes
│   │   ├── service.py           # Shared review pipeline
│   │   ├── diff_parser.py       # Unified diff → structured changes
│   │   ├── static_analysis.py   # Bandit / Pylint / Radon + AST rules
│   │   ├── llm_summary.py       # Groq client + offline fallback
│   │   ├── github.py            # GitHub API + webhook verification
│   │   └── ml/                  # features.py · model.py · train.py
│   ├── cli/                     # Command-line interface
│   ├── scripts/                 # Dataset collection, EDA, retraining
│   ├── notebooks/               # Dataset & model comparison notebook
│   ├── artifacts/               # Trained model, metrics, plots
│   ├── tests/                   # pytest suite
│   └── Dockerfile · render.yaml · railway.json
└── ai_ml_project.ipynb          # Full ML pipeline notebook
```

## 🧪 Tests

```bash
cd intelligent_code_review
pytest
```

## 🛠️ Tech Stack

**Backend:** Python, FastAPI, Pydantic · **ML:** scikit-learn, pandas, NumPy · **Analysis:** Bandit, Pylint, Radon, Python AST · **LLM:** Groq · **DevOps:** Docker, GitHub Actions, Render, Railway

---

<div align="center">
⭐ If you found this project useful, consider giving it a star!
</div>
