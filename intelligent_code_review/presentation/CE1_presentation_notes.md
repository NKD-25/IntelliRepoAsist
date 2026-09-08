# Presentation Notes — Intelligent Code Review Assistant (CE-1)

One slide per component. Use the graphs from `presentation/graphs/`. Screenshots
of the cleaned dataset are produced by running `scripts/eda.py` (see
"Data Cleaning" section for the exact command + where to get the screenshot).

Run instructions (how to run the project) are at the very bottom of this file
and also in `README.md`.

---

## Slide 1 — Project Title & Overview

**Title:** Intelligent Code Review Assistant
**Subtitle:** Predicting bug-proneness in GitHub pull requests with ML + LLM

**Overview (3–4 bullets max):**
- Takes a GitHub PR diff, parses it into structured per-file changes.
- Runs static analysis (bandit, pylint, radon + custom AST rules) for
  security & quality issues.
- An ML model scores every changed file with a **bug-proneness probability (0–1)**.
- An LLM (Groq, model set via `GROQ_MODEL`, e.g. `openai/gpt-oss-120b`) writes a plain-English summary and
  the top risks.
- Delivered as a **FastAPI service**, a **CLI**, and a **GitHub webhook** that
  auto-comments on PRs.

**Architecture diagram (ASCII ok):**
```
GitHub PR → diff_parser → static_analysis → ml.features → ml.model (score)
                                     └────────────┐
                                                └→ llm_summary → ReviewResponse
FastAPI /review · /webhook/github · /health  ·  CLI: python -m review_cli
```

---

## Slide 2 — Problem Statement

**Real-world problem:**
- Manual code review is **slow, inconsistent, and expensive**; reviewers miss
  bugs and vulnerabilities under PR pressure.
- New code with risky patterns (SQL injection, unsafe deserialization, eval,
  hardcoded secrets) keeps reaching production.
- No easy way to **prioritize which files to review first**.

**How AI/ML addresses it:**
- **Static analysis** catches known risk patterns automatically.
- **ML (bug-proneness model)** predicts *which files are most likely to break*,
  so reviewers focus on high-risk diffs.
- **LLM** converts a huge diff into a short, readable summary + ranked risks.
- Webhook integration lets the assistant review *every* PR automatically.

---

## Slide 3 — Objectives

1. **Parse** GitHub PR unified diffs into structured file changes (files,
   hunks, added/deleted lines).
2. **Detect** security & quality issues via static analysis (bandit, pylint,
   radon + 5 custom AST detectors).
3. **Build** an ML model that predicts per-file **bug-proneness (0–1)** with a
   documented heuristic fallback.
4. **Generate** plain-English summaries and top risks with an LLM (Groq,
   model configurable via `GROQ_MODEL`), with an offline fallback.
5. **Deliver** the system as a FastAPI service + CLI + GitHub webhook that
   auto-comments on PRs, fully Dockerized.

---

## Slide 4 — Dataset Collection & Description

- **Source:** GitHub REST API v3 (public repos), via `scripts/collect_dataset.py`.
  Example repos: `fastapi/fastapi`, `psf/requests`, `pallets/flask`,
  `pydantic/pydantic`, `django/django` (+10 more in `repos.yaml`).
- **Records:** one row per changed **Python file per commit**. Real run:
  **2,654 rows** from 15 repos; demo/synthetic fallback: 1,500 rows
  (`scripts/generate_demo_dataset.py`).
- **Format:** **JSONL** (`artifacts/dataset.jsonl`) — one JSON object per
  line, easy for pandas / streaming.
- **Columns (25):** 21 numeric **features** + 1 **target** `is_buggy` +
  3 **metadata** (`file_path`, `repo`, `commit_sha`).
- **Data types:** 21 × `float64`, 1 × `int64` (target), 3 × `object` (meta).

**Feature groups table:**

| Group | Features |
|---|---|
| Diff size | `lines_added`, `lines_deleted`, `hunk_count`, `is_new_file`, `lines_ratio` |
| Code structure | `cyclomatic_complexity`, `nesting_depth`, `sloc`, `num_imports`, `num_functions`, `num_classes` |
| Risk signals | `risky_api_count`, `has_eval_exec`, `has_unsafe_yaml`, `has_hardcoded_secret`, `has_unsafe_deserialization`, `has_sql_injection` |
| History | `churn_30d`, `churn_90d`, `num_authors_30d`, `bug_count_6m` |
| Target | `is_buggy` (0 = clean, 1 = buggy) |

**Labeling:** a commit whose message matches `fix | bug | issue # | patch |
error | crash | defect | fault | resolve | repair` is a *bug fix*; its changed
files are labeled `is_buggy=1`, other recent commits supply `is_buggy=0`.

---

## Slide 5 — Data Cleaning

- Only **`.py` files with added lines** are kept; binary and deleted files are
  skipped (`app/diff_parser.py`).
- **Duplicates:** 0 exact duplicates found; pipeline dedupes on
  `(file_path, commit_sha)` just in case.
- **Irrelevant columns dropped for modeling:** `file_path`, `repo`,
  `commit_sha` (kept only for grouping during EDA).
- **Inconsistent data:** feature extraction normalizes everything to
  `float`; booleans stored as `0.0/1.0`.
- Outliers are only **clipped for plots** (98th percentile), not removed from
  training data.

---

## Slide 6 — Missing Values

- **Identification:** `df.isna().sum()` on all 25 columns.
- **Result:** **0 missing values** in the full dataset.
- **Treatment (built into the pipeline so data is never NaN):**
  - History features (`churn_30d`, `churn_90d`, `num_authors_30d`,
    `bug_count_6m`) default to **0** when no history is available
    (`app/ml/features.py → DEFAULT_HISTORY`).
  - Complexity/metrics fall back to an **AST-based estimate** when `radon` is
    unavailable (`app/static_analysis.py`).
- **Verification:** EDA re-checks missing counts after cleaning (all zero).

---

## Slide 7 — Categorical Data Encoding

- All **21 features are numeric by construction** → no one-hot / label
  encoding needed.
- Boolean risk flags (`has_eval_exec`, `has_sql_injection`,
  `has_hardcoded_secret`, `has_unsafe_yaml`, `has_unsafe_deserialization`)
  are stored as **0/1 floats**.
- Target `is_buggy` is **binary (0/1)**, equivalent to label encoding.
- `repo` is treated as a grouping/metadata column, not a model feature;
  a **per-repo sample cap** keeps the dataset representative across projects.

---

## Slide 8 — Exploratory Data Analysis & Visualization

**Graphs (all in `presentation/graphs/`):**

1. **`01_class_distribution.png`** — target balance.
   *Obs:* buggy = **918 (34.6%)**, clean = **1,736 (65.4%)** → imbalanced,
   so training uses `class_weight='balanced'`.
2. **`02_feature_histograms.png`** — distributions by class.
   *Obs:* buggy files skew to higher `lines_added`, `cyclomatic_complexity`,
   `churn_30d`, `risky_api_count`, `sloc`, `nesting_depth`. Clean files
   cluster at low values. Right-skewed columns (clipped at 98th %tile on plot).
3. **`03_correlation_heatmap.png`** — feature correlation with target.
   *Obs:* strongest `r` with `is_buggy`: `nesting_depth` (0.150),
   `is_new_file` (0.133), `num_imports` (0.097),
   `lines_ratio` (0.083), `num_functions` (0.062). Features are only
   mildly inter-correlated, so the model can use several jointly.
4. **`04_boxplots_vs_target.png`** — buggy vs clean medians.
   *Obs:* buggy files show **higher median + longer upper tail** for
   `risky_api_count`, complexity, `churn_30d`, `bug_count_6m`.
5. **`05_feature_importance.png`** — RandomForest importances.
   *Obs:* top drivers = `sloc`, `lines_added`, `nesting_depth`, `lines_ratio`,
   `lines_deleted`, `hunk_count` → code size + structure matter most.
6. **`06_bug_rate_by_repo.png`** — bug ratio per repository.
   *Obs:* bug rate differs across repos → per-repo cap keeps sampling fair.
7. **`07_churn_vs_bug.png`** — buggy ratio vs `churn_30d` bins.
   *Obs:* buggy ratio **rises monotonically with churn** → churn is a leading
   indicator of bug risk.

---

## Slide 9 — Feature Selection / Engineering

- **Engineered features:** `lines_ratio` (added / total lines), `risky_api_count`
  (sum of medium/high static findings), binary `has_*` risk flags from the
  custom detectors.
- **X (features, 21 columns):** `FEATURE_NAMES` from `app/ml/features.py`.
- **y (target):** `is_buggy` (binary).
- **Split:** 80/20 stratified `train_test_split` (used for EDA importance &
  model evaluation).
- Selection judged by domain rationale + RandomForest importances (Slide 8,
  graph 5) → kept all 21; history/size/complexity strongest.

---

## Slide 10 — Pre-Processing Dataset Screenshot

- Run EDA to print + screenshot the cleaned table:
  ```
  python scripts/eda.py artifacts/dataset.jsonl --outdir presentation/graphs
  ```
→ Section "5) FINAL PREPROCESSED SAMPLE (first 8 rows)" is the screenshot
   you paste into the slide (21 float features + `is_buggy`, no NaN,
   2,654 × 25 shape).
- Sample row (real data, from the run):
  ```
  lines_added=2.0  lines_deleted=2.0  hunk_count=2.0  nesting_depth=9.0
  cyclomatic_complexity=0.0  sloc=11.0  risky_api_count=0.0
  churn_30d=0.0  churn_90d=0.0  bug_count_6m=0.0  lines_ratio=0.5  is_buggy=1
  ```
- Artifacts after training: `artifacts/model.joblib`,
  `artifacts/feature_config.json` (feature names, algorithm, class dist,
  accuracy, ROC-AUC).

---

## Slide 11 — Conclusion (CE-1)

- Built the **complete data pipeline** for the Intelligent Code Review
  Assistant: GitHub diff collection → structured parsing → static analysis →
  a clean, numeric 21-feature dataset with a binary `is_buggy` label.
- Dataset is **cleaned, transformed and analysed** → **real data collected
  from GitHub** (15 repos incl. fastapi/fastapi, psf/requests, pallets/flask,
  pydantic/pydantic, django/django): **2,654 samples**, 21 features; trained
  GradientBoosting reaches **~68% test accuracy** on this realistic scale.
- EDA confirmed meaningful signals: buggy files have more churn, complexity,
  risk-API usage, and past bugs.
- No missing values, no encoding needed (all numeric), duplicates handled,
  metadata isolated from features.
- Everything above is packaged in a runnable project (API + CLI + tests:
  36 passing).

---

## Slide 12 — Project Planning & Future Scope

**Next steps (model development):**
1. **Train the classifier** (`python -m app.ml.train --repos ...`):
   GradientBoosting / RandomForest; report class distribution, accuracy,
   ROC-AUC, top-10 importances; save `model.joblib` + `feature_config.json`.
2. **Serve the trained model** through `/review` and the GitHub webhook so PRs
   get ML-scored automatically.
3. **Better labels:** link issue-tracker "bug" labels instead of message
   heuristics; clone repos for real git history (churn, authors).

**Future scope:**
- Extend static-analysis rules & analyzers to **other languages** (JS/TS/Go).
- Add **CI retraining** (re-train on new fixes monthly), drift monitoring,
  precision/recall tuning per repo.
- Cache reviews (store results for `/report/<pr>` in a real DB), UI dashboard.
- Allow humans to **rate review comments** and fine-tune the LLM prompt.

---

# How to run the project

## 1. Setup (Windows, PowerShell)

```powershell
cd intelligent_code_review
py -3.11 -m venv .venv            # or python -m venv .venv (3.11+)
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create `.env` from `.env.example` (optional keys; everything runs without them):

```powershell
Copy-Item .env.example .env
# then edit .env: GITHUB_TOKEN=...  GROQ_API_KEY=...  GITHUB_WEBHOOK_SECRET=...
```

## 2. Run the API

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Check it: `Invoke-RestMethod http://localhost:8000/health`

Review a diff:
```powershell
$diff = Get-Content -Raw sample.diff
Invoke-RestMethod -Uri http://localhost:8000/review -Method Post -ContentType 'application/json' `
  -Body (@{ diff = $diff } | ConvertTo-Json)
```

## 3. Run the CLI (3 modes)

```powershell
python -m review_cli --diff sample.diff           # local diff file
python -m review_cli --pr https://github.com/org/repo/pull/42   # needs GITHUB_TOKEN
python -m review_cli --repo https://github.com/org/repo --base main --head feature-branch
python -m review_cli --diff sample.diff --json    # raw JSON
```

## 4. Run the tests

```powershell
python -m pytest -v
```

## 5. Build the training dataset from real repos

```powershell
# 1) Export your token (GitHub REST API)
$env:GITHUB_TOKEN = "ghp_..."          # or set it in .env
# 2) One command: collect fresh data + merge into dataset + retrain model
python scripts/retrain.py --repo-list repos.yaml --max-files-per-repo 200
# 3) EDA on the real dataset (prints stats + writes graphs + the "screenshot" table)
python scripts/eda.py artifacts/dataset.jsonl --outdir presentation/graphs
```

`repos.yaml` contains 15 public Python repos (fastapi, requests, flask,
pydantic, django, …) — `scripts/retrain.py` grows `artifacts/dataset.jsonl`
(dedupe by repo+commit+file) and retrains `model.joblib` in one step.

Without a token it still works but GitHub rate-limits unauthenticated requests
(≈60/hour), so the run may only collect a small batch (fine for a demo).

## 6. Demo dataset + EDA graphs (offline, no token)

```powershell
python scripts/generate_demo_dataset.py --output artifacts/dataset_demo.jsonl --n-samples 1500
python scripts/eda.py artifacts/dataset_demo.jsonl --outdir presentation/graphs
```

## 7. Docker

```powershell
docker build -t intelligent-code-review .
docker run --rm -p 8000:8000 --env-file .env intelligent-code-review
```

## 8. GitHub webhook (auto-comment on PRs)

1. Deploy the service (Render `render.yaml` or Railway `railway.json`).
2. Repo → Settings → Webhooks → Add webhook.
3. Payload URL: `https://<your-domain>/webhook/github`; Content type: JSON.
4. Select the **Pull requests** event; leave **Just the push event**? No —
   choose "Let me select individual events" → **Pull requests**.
5. Secret = `GITHUB_WEBHOOK_SECRET` from `.env`.
6. On `pull_request.opened`/`synchronize`, the assistant posts a summary
   comment + up to 5 inline comments on high-severity issues.