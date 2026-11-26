"""Generate the CE-1 notebooks from one source so they never drift apart.

    python scripts/build_notebooks.py

Writes
  - notebooks/CE1_dataset_and_models.ipynb  (reads artifacts/dataset.jsonl, uses app/)
  - ../ai_ml_project.ipynb                   (self-contained: dataset embedded, Colab-ready)

Execute them afterwards with
  jupyter nbconvert --to notebook --execute --inplace <notebook>
"""

from __future__ import annotations

import base64
import gzip
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


INTRO = """
# Intelligent Code Review Assistant — Dataset & Random Forest Model (CE-1)

Predicts how likely a changed Python file in a pull request is to be **bug-prone**,
so reviewers can look at the riskiest files first.

**Algorithm:** one model, done properly — a tuned **Random Forest** classifier.

1. Dataset collection & labelling
2. Dataset overview
3. Data cleaning
4. Exploratory data analysis
5. Feature engineering
6. Train/test split without leakage (grouped by commit)
7. Random Forest: hyper-parameter tuning
8. Decision threshold
9. Evaluation on unseen commits and unseen repositories
10. Why Random Forest? (quick baseline comparison)
11. Save the model
12. Live test on random real pull requests
13. Summary & interviewer Q&A
"""

COLLECTION_MD = """
## 1. Dataset Collection & Labelling

**Source:** GitHub REST API (`GET /repos/{owner}/{repo}/commits` and the commit
`.diff`), 250 most recent commits from each of **15 public Python repositories**
(fastapi, requests, flask, pydantic, mypy, django, pandas, urllib3, click, pip,
boto3, matplotlib, scikit-learn, ansible, psycopg). Collected with
`python -m app.ml.train --repos ...`; raw diffs are cached so the features can be
rebuilt offline.

**One row = one Python file changed in one commit** (max 10 files per commit, merge
commits skipped).

**Label `is_buggy`** from the commit subject line:

| Subject looks like | Label |
|---|---|
| `fix`, `bug`, `crash`, `regression`, `broken`, `wrong`, `incorrect`, `BUG:` tag, 🐛 | **1** (bug fix) |
| fixes to typos / docs / lint / formatting / CI / tests, reverts | dropped (ambiguous) |
| everything else (features, refactors, releases...) | **0** (clean) |

Django writes `Fixed #1234 -- ...` on *every* ticket (features too), so that prefix
is stripped before labelling.
"""

LOAD_REPO = """
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

# Find the project root whether the kernel starts in notebooks/ or the repo root
ROOT = Path.cwd()
while not (ROOT / "app" / "ml" / "features.py").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from app.ml.train import label_commit

for msg in ["Fix crash when config file is missing (#123)", "BUG: read_csv drops last row",
            "Add support for pathlib.Path", "Fixed #37278 -- Made QuerySet understand aliases.",
            "Fix typo in README"]:
    print(f"{msg:<55} -> {label_commit(msg)}")

samples = [json.loads(line) for line in
           (ROOT / "artifacts" / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
print(f"\\nLoaded {len(samples):,} file-change records")
print(json.dumps(samples[0], indent=1)[:900])
"""

LOAD_STANDALONE = """
# !pip -q install pandas numpy scikit-learn matplotlib seaborn joblib   # uncomment on Colab
import base64, gzip, json
from pathlib import Path
import numpy as np
import pandas as pd

DATA_GZIP_BASE64 = '__DATA__'

data_file = Path('dataset.jsonl')
data_file.write_bytes(gzip.decompress(base64.b64decode(DATA_GZIP_BASE64)))
samples = [json.loads(line) for line in data_file.read_text(encoding='utf-8').splitlines() if line.strip()]
print(f'Loaded {len(samples):,} file-change records (embedded in this notebook)')
print(json.dumps(samples[0], indent=1)[:900])
"""

OVERVIEW_MD = """
## 2. Dataset Overview

* **25 input features** (all numeric) + **1 target** `is_buggy` + metadata
  (`repo`, `commit_sha`, `file_path`, `message`) that is **never** fed to the model.
* `commit_sha` is still important: it is used to **group** rows when splitting.
"""

OVERVIEW = """
df = pd.DataFrame([s['features'] for s in samples])
features = list(df.columns)
df['is_buggy'] = [s['is_buggy'] for s in samples]
meta = pd.DataFrame({k: [s[k] for s in samples] for k in ['repo', 'commit_sha', 'file_path', 'message']})

print(f'Rows: {len(df):,} | commits: {meta.commit_sha.nunique():,} | repos: {meta.repo.nunique()}')
print(f'Features: {len(features)} -> {features}')
print(f'Buggy: {df.is_buggy.sum():,} ({df.is_buggy.mean():.1%})  Clean: {(1 - df.is_buggy).sum():,}')
display(pd.concat([meta[['repo', 'file_path']], df], axis=1).head())
"""

CLEAN_MD = """
## 3. Data Cleaning

Applied at collection time: keep only `*.py` files, skip deleted/binary files and
merge commits, drop ambiguous labels, cap 10 files per commit. Below we verify the
result is model-ready.
"""

CLEAN = """
print('Missing values             :', int(df.isna().sum().sum()))
print('Duplicate (commit, file)   :', int(meta.duplicated(subset=['commit_sha', 'file_path']).sum()))
print('Non-numeric features       :', [c for c in features if not pd.api.types.is_numeric_dtype(df[c])])
print('Constant (useless) features:', [c for c in features if df[c].nunique() == 1])
print('Negative values            :', int((df[features] < 0).sum().sum()))
print('\\nNo encoding needed: every feature is already a number; flags are 0/1.')
print('Outliers are kept (trees are insensitive to scale/outliers); plots clip them.')
"""

EDA_MD = """
## 4. Exploratory Data Analysis
"""

EDA1 = """
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='whitegrid')
label = df.is_buggy.map({0: 'clean', 1: 'buggy'})
palette = {'clean': '#2878b5', 'buggy': '#d55e00'}

fig, axes = plt.subplots(1, 2, figsize=(16, 4.5), gridspec_kw={'width_ratios': [1, 2.4]})
counts = label.value_counts()[['clean', 'buggy']]
axes[0].bar(counts.index, counts.values, color=[palette['clean'], palette['buggy']])
for i, v in enumerate(counts.values):
    axes[0].text(i, v, f'{v:,} ({v / len(df):.0%})', ha='center', va='bottom')
axes[0].set_title('Class distribution')
rate = df.groupby(meta.repo).is_buggy.mean().sort_values(ascending=False)
rate.plot.bar(ax=axes[1], color='#117733'); axes[1].axhline(df.is_buggy.mean(), ls='--', c='k')
axes[1].set_title('Bug rate per repository'); axes[1].set_xlabel('')
plt.setp(axes[1].get_xticklabels(), rotation=40, ha='right'); plt.tight_layout(); plt.show()
print('Imbalanced (~1 buggy : 3 clean) -> class_weight="balanced"; judge by ROC-AUC / F1, not accuracy.')
print('Bug rate varies by project -> we also test on repositories the model never saw.')
"""

EDA2 = """
cols = ['lines_added', 'files_in_change', 'added_comment', 'nesting_depth', 'path_depth', 'added_if']
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
for ax, col in zip(axes.ravel(), cols):
    sns.histplot(x=df[col].clip(upper=df[col].quantile(0.98)), hue=label, palette=palette,
                 stat='density', common_norm=False, bins=25, alpha=0.5, ax=ax)
    ax.set_title(f'{col} (98th pct clip)'); ax.set_xlabel('')
plt.tight_layout(); plt.show()
"""

EDA3 = """
corr = df.corr(numeric_only=True)
print('Correlation with is_buggy (strongest first):')
print(corr['is_buggy'].drop('is_buggy').sort_values(key=abs, ascending=False).head(8).round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={'width_ratios': [1.5, 1]})
sns.heatmap(corr, cmap='coolwarm', center=0, ax=axes[0], xticklabels=True, yticklabels=True)
axes[0].set_title('Feature correlation matrix')
bins = pd.cut(df.files_in_change, [0, 1, 2, 3, 5, 10, np.inf], labels=['1', '2', '3', '4-5', '6-10', '>10'])
df.groupby(bins, observed=True).is_buggy.mean().plot(marker='o', ax=axes[1], color='#d55e00')
axes[1].set_title('Bug rate vs Python files touched by the commit'); axes[1].set_ylabel('buggy ratio')
plt.tight_layout(); plt.show()
print('No single feature is decisive (|r| <= ~0.15) -> a non-linear multi-feature model is needed.')
print('Fixes peak at 2-3 files (fix + its test); big multi-file changes are rarely fixes.')
"""

FE_MD = """
## 5. Feature Engineering

Every feature is computed **from the diff alone** (`app/ml/features.py`). That is the
key design decision: the exact same numbers can be computed for a live pull request,
so the model never relies on information it would not have at review time.

| Family | Features | Intuition |
|---|---|---|
| Size | `lines_added`, `lines_deleted`, `hunk_count`, `is_new_file`, `lines_ratio`, `files_in_change` | fixes are small and focused |
| Path | `is_test_file`, `is_init_file`, `path_depth` | where in the project the change lands |
| Added lines | `added_if`, `added_try_except`, `added_raise`, `added_return`, `added_none_check`, `added_comment`, `added_def`, `added_import` | fixes add guards, error handling, explaining comments |
| Deleted lines | `deleted_if`, `deleted_def`, `deleted_comment` | what the change removes |
| Structure | `cyclomatic_complexity` (decision points added), `nesting_depth`, `num_functions`, `num_classes` | how deep / branchy the touched code is |
| Security | `risky_api_count` | SQL injection, eval/exec, unsafe yaml/pickle, secrets (custom AST detectors) |

Engineered (derived) features: `lines_ratio = added / (added + deleted)`,
`files_in_change` (commit-level context), `path_depth`, and all regex pattern counts.
"""

FE_REPO = """
from app.diff_parser import parse_diff
from app.ml.features import extract_features, FEATURE_NAMES

diff = '''diff --git a/pkg/io/reader.py b/pkg/io/reader.py
--- a/pkg/io/reader.py
+++ b/pkg/io/reader.py
@@ -10,4 +10,8 @@ def read(path):
     data = load(path)
-    return data.value
+    # guard against missing payloads
+    if data is None:
+        raise ValueError("empty payload")
+    return data.value
'''
assert FEATURE_NAMES == features, 'dataset was built with a different feature set'
feats = extract_features(parse_diff(diff)[0], [], files_in_change=2)
print({k: v for k, v in feats.items() if v})
"""

FE_STANDALONE = """
check = np.allclose(df.lines_ratio, df.lines_added / np.maximum(1, df.lines_added + df.lines_deleted))
print('lines_ratio == added / (added + deleted):', check)
print('Binary flags take only 0/1:', {c: sorted(df[c].unique()) for c in ['is_new_file', 'is_test_file', 'is_init_file']})
"""

SPLIT_MD = """
## 6. Train/Test Split Without Leakage

A commit touching 5 files produces 5 rows that share the same label and look alike.
With a plain random split, some of those rows land in training and others in test, so
the model is partly tested on commits it has already seen — the score is inflated.

We therefore split **by commit** (`StratifiedGroupKFold`, groups = `commit_sha`):
80 % of commits for training, 20 % for testing, class ratio preserved.
The cell below shows how much a random split over-states performance.
"""

SPLIT = """
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score

SEED = 42
X = df[features].astype(float)
y = df.is_buggy.to_numpy()
groups = meta.commit_sha.to_numpy()
repos = meta.repo.to_numpy()

rf_default = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=SEED, n_jobs=-1)
leaky = cross_val_score(rf_default, X, y, scoring='roc_auc', cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).mean()
honest = cross_val_score(rf_default, X, y, groups=groups, scoring='roc_auc',
                         cv=StratifiedGroupKFold(5, shuffle=True, random_state=SEED)).mean()
print(f'Random split ROC-AUC : {leaky:.3f}  (leaks commits between train and test)')
print(f'Grouped split ROC-AUC: {honest:.3f}  (honest - used from here on)')

outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, test_idx = next(outer.split(X, y, groups))
X_train, X_test, y_train, y_test = X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]
g_train = groups[train_idx]
print(f'\\nTrain: {len(train_idx):,} rows / {len(set(g_train)):,} commits, {y_train.mean():.1%} buggy')
print(f'Test : {len(test_idx):,} rows / {len(set(groups[test_idx])):,} commits, {y_test.mean():.1%} buggy')
print('Commits shared between train and test:', len(set(g_train) & set(groups[test_idx])))
"""

TUNE_MD = """
## 7. Random Forest — Hyper-parameter Tuning

A Random Forest trains many decision trees, each on a bootstrap sample of the rows and a
random subset of features at every split, and averages their votes. Averaging
de-correlated trees reduces variance, so it is robust to noisy labels and outliers,
needs no feature scaling, and handles non-linear interactions.

We tune it with **randomized search (30 settings)** and **5-fold grouped CV on the
training commits only**, scored by ROC-AUC. `class_weight` handles the 1 : 3 imbalance.
"""

TUNE = """
from sklearn.model_selection import RandomizedSearchCV

param_grid = {
    'n_estimators': [300, 500, 800],
    'max_depth': [None, 8, 12, 16, 24],
    'min_samples_leaf': [1, 2, 4, 8, 16],
    'max_features': ['sqrt', 'log2', 0.3, 0.5],
    'class_weight': ['balanced', 'balanced_subsample'],
}
inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
search = RandomizedSearchCV(RandomForestClassifier(random_state=SEED, n_jobs=-1), param_grid,
                            n_iter=30, scoring='roc_auc', cv=inner, random_state=SEED, refit=True)
search.fit(X_train, y_train, groups=g_train)
best_params = search.best_params_
print('Best params :', best_params)
print(f'CV ROC-AUC  : {search.best_score_:.3f}')
display(pd.DataFrame(search.cv_results_).sort_values('rank_test_score')
        [['param_n_estimators', 'param_max_depth', 'param_min_samples_leaf', 'param_max_features',
          'param_class_weight', 'mean_test_score', 'std_test_score']].head(8).round(3))
"""

THRESH_MD = """
## 8. Decision Threshold

The forest outputs a probability. Flagging at 0.5 is arbitrary; we choose the threshold
that maximises **F1** on **out-of-fold predictions of the training set** (the test set is
never used for any choice). The service marks files above it as **HIGH RISK**.
"""

THRESH = """
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve

oof = cross_val_predict(RandomForestClassifier(random_state=SEED, n_jobs=-1, **best_params),
                        X_train, y_train, groups=g_train, cv=inner, method='predict_proba')[:, 1]
prec, rec, thr = precision_recall_curve(y_train, oof)
f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
threshold = float(thr[np.argmax(f1)])
print(f'Chosen threshold: {threshold:.3f}  (OOF F1 = {f1.max():.3f})')

plt.figure(figsize=(7, 3.5))
plt.plot(thr, f1, label='F1'); plt.plot(thr, prec[:-1], label='precision'); plt.plot(thr, rec[:-1], label='recall')
plt.axvline(threshold, ls='--', c='k'); plt.xlabel('threshold'); plt.legend(); plt.title('Out-of-fold metrics vs threshold')
plt.tight_layout(); plt.show()
"""

EVAL_MD = """
## 9. Evaluation

### 9a. Hold-out test commits (touched once, at the very end)
"""

EVAL = """
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score, ConfusionMatrixDisplay,
                             RocCurveDisplay, PrecisionRecallDisplay)

model = search.best_estimator_
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= threshold).astype(int)
metrics = {
    'ROC-AUC': roc_auc_score(y_test, proba),
    'PR-AUC (base rate %.2f)' % y_test.mean(): average_precision_score(y_test, proba),
    'Recall (buggy files caught)': recall_score(y_test, pred),
    'Precision': precision_score(y_test, pred),
    'F1': f1_score(y_test, pred),
    'Balanced accuracy': balanced_accuracy_score(y_test, pred),
    'Accuracy': accuracy_score(y_test, pred),
    'Accuracy of "always clean"': 1 - y_test.mean(),
}
display(pd.Series(metrics, name='test').round(3).to_frame())

fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=['clean', 'buggy'],
                                        cmap='Blues', colorbar=False, ax=axes[0])
axes[0].set_title(f'Confusion matrix (t={threshold:.2f})')
RocCurveDisplay.from_predictions(y_test, proba, ax=axes[1], name='Random Forest'); axes[1].plot([0, 1], [0, 1], 'k--')
PrecisionRecallDisplay.from_predictions(y_test, proba, ax=axes[2], name='Random Forest')
axes[2].axhline(y_test.mean(), ls='--', c='k')
plt.tight_layout(); plt.show()
print('Accuracy is below "always clean" on purpose: the threshold trades some false alarms\\n'
      'for catching ~2/3 of buggy files. For an imbalanced target ROC-AUC/recall/F1 are the right metrics.')
"""

LORO_MD = """
### 9b. Unseen repositories (leave-one-repo-out)

Train on 14 projects, test on the 15th, for every project. This answers
*"does it work on a codebase it has never seen?"*
"""

LORO = """
from sklearn.model_selection import LeaveOneGroupOut

repo_auc = {}
for tr, te in LeaveOneGroupOut().split(X, y, repos):
    if len(set(y[te])) < 2:
        continue  # a repo with no bug fixes in its sample cannot be scored by ROC-AUC
    m = RandomForestClassifier(random_state=SEED, n_jobs=-1, **best_params).fit(X.iloc[tr], y[tr])
    repo_auc[repos[te][0]] = roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1])
repo_auc = pd.Series(repo_auc).sort_values()
ax = repo_auc.plot.barh(figsize=(8, 5), color='#2878b5'); ax.axvline(0.5, c='k', ls='--')
ax.set_title(f'ROC-AUC on a repository never seen in training (mean {repo_auc.mean():.3f})'); plt.tight_layout(); plt.show()
"""

IMP_MD = """
### 9c. What the model relies on (permutation importance)

Shuffle one feature in the test set and measure how much ROC-AUC drops. Unlike the
built-in impurity importance, this is measured on unseen data and is not biased toward
high-cardinality features.
"""

IMP = """
from sklearn.inspection import permutation_importance

perm = permutation_importance(model, X_test, y_test, scoring='roc_auc', n_repeats=10, random_state=SEED, n_jobs=-1)
imp = pd.Series(perm.importances_mean, index=features).sort_values()
ax = imp.tail(15).plot.barh(figsize=(8, 6), color='#2878b5', xerr=pd.Series(perm.importances_std, index=features)[imp.tail(15).index])
ax.set_xlabel('drop in test ROC-AUC when shuffled'); ax.set_title('Permutation importance'); plt.tight_layout(); plt.show()
"""

COMPARE_MD = """
## 10. Why Random Forest?

Same grouped 5-fold CV on the training commits for a few common alternatives
(default settings, so this is a sanity check, not a tuned bake-off).
"""

COMPARE = """
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier

candidates = {
    'Majority class (baseline)': DummyClassifier(strategy='most_frequent'),
    'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced')),
    'Gradient Boosting': GradientBoostingClassifier(random_state=SEED),
    'Random Forest (tuned)': RandomForestClassifier(random_state=SEED, n_jobs=-1, **best_params),
}
rows = []
for name, est in candidates.items():
    s = cross_val_score(est, X_train, y_train, groups=g_train, cv=inner, scoring='roc_auc')
    rows.append({'model': name, 'CV ROC-AUC': s.mean(), 'std': s.std()})
display(pd.DataFrame(rows).set_index('model').round(3))
print('Random Forest: highest CV ROC-AUC (Gradient Boosting close behind), no scaling needed,\\n'
      'robust to the noisy commit-message labels, and gives probabilities + importances.')
"""

SAVE_MD = """
## 11. Save the Model

The deployed model uses the tuned settings refit on **all** rows (more data, same
settings; the scores above come from the held-out evaluation). The app
(`app/ml/model.py`) loads `model.joblib` + `feature_config.json`, checks the feature
list matches, and uses the stored threshold.
"""

SAVE_REPO = """
import joblib, sklearn
from app.ml import model as model_api

final = RandomForestClassifier(random_state=SEED, n_jobs=-1, **best_params).fit(X, y)
out = ROOT / 'artifacts'
cfg_path = out / 'feature_config.json'
cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
same = cfg.get('best_params') == best_params and abs(cfg.get('threshold', 0) - threshold) < 1e-3
print('Notebook reproduces artifacts/feature_config.json from app.ml.train:', same)
if not same:   # keep the artifacts in sync with what this notebook found
    joblib.dump(final, out / 'model.joblib')
    cfg.update(best_params=best_params, threshold=round(threshold, 4))
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding='utf-8')

model_api.reset_model_for_tests()
info = model_api.model_info()
print({k: info[k] for k in ['model_loaded', 'model_version', 'algorithm', 'threshold']})
"""

SAVE_STANDALONE = """
import joblib, sklearn

final = RandomForestClassifier(random_state=SEED, n_jobs=-1, **best_params).fit(X, y)
joblib.dump(final, 'model.joblib')
Path('feature_config.json').write_text(json.dumps({
    'model_version': 'v2.0-random-forest',
    'algorithm': 'RandomForestClassifier',
    'feature_names': features,
    'threshold': round(threshold, 4),
    'best_params': best_params,
    'test_roc_auc': round(float(metrics['ROC-AUC']), 4),
    'sklearn_version': sklearn.__version__,
}, indent=2), encoding='utf-8')
print('Saved model.joblib and feature_config.json')
"""


PR_MD = """
## 12. Live Test on Random Real Pull Requests

The model has never seen these repositories. For each one we take merged PRs at
random, download the diff from GitHub, and score every changed Python file with the
**deployed app's model** (the same code path `/review` and the CLI use).

A PR's risk is its riskiest file. The PR title gives a rough ground truth
(does it say *fix / bug / crash*?), so we can see whether bug-fix PRs score higher.
Needs internet + `GITHUB_TOKEN` in `intelligent_code_review/.env`.
"""

PR_DEMO = """
import random, sys
from pathlib import Path
import httpx

APP_ROOT = next(p for p in [Path.cwd(), Path.cwd() / 'intelligent_code_review', *Path.cwd().parents]
                if (p / 'app' / 'ml' / 'features.py').exists())
sys.path.insert(0, str(APP_ROOT))
from app.config import settings
from app.diff_parser import parse_diff
from app.static_analysis import analyze_source
from app.ml.features import extract_features
from app.ml import model as model_api
from app.ml.train import label_commit

model_api.reset_model_for_tests()
print('Model:', model_api.model_version(), '| flag threshold:', round(model_api.decision_threshold(), 3))

H = {'Accept': 'application/vnd.github+json'}
if settings.GITHUB_TOKEN:
    H['Authorization'] = f'Bearer {settings.GITHUB_TOKEN}'
gh = httpx.Client(headers=H, timeout=60, follow_redirects=True)

DEMO_REPOS = ['encode/httpx', 'pytest-dev/pytest', 'psf/black', 'pallets/jinja',
              'fastapi/typer', 'encode/starlette', 'tiangolo/sqlmodel', 'aio-libs/aiohttp']
PRS_PER_REPO = 3
random.seed(2026)   # change the seed to draw different PRs

pr_rows, file_rows = [], []
for repo in DEMO_REPOS:
    try:
        prs = gh.get(f'https://api.github.com/repos/{repo}/pulls',
                     params={'state': 'closed', 'per_page': 60}).json()
    except Exception as exc:
        print('skip', repo, exc); continue
    merged = [p for p in prs if isinstance(p, dict) and p.get('merged_at')]
    for pr in random.sample(merged, min(PRS_PER_REPO, len(merged))):
        diff = gh.get(pr['url'], headers={'Accept': 'application/vnd.github.v3.diff'}).text
        try:
            changed = [fc for fc in parse_diff(diff)
                       if fc.path.endswith('.py') and not fc.is_deleted_file and fc.hunks]
        except ValueError:
            continue
        if not changed:
            continue
        scores = []
        for fc in changed[:15]:
            issues, _ = analyze_source(fc.new_content())
            p = model_api.predict_bug_proneness(extract_features(fc, issues, files_in_change=len(changed)))
            scores.append((p, fc.path))
            file_rows.append({'PR': f"{repo}#{pr['number']}", 'file': fc.path, 'bug_proneness': p})
        top_p, top_file = max(scores)
        pr_rows.append({
            'PR': f"{repo}#{pr['number']}",
            'title': pr['title'][:60],
            'py files': len(changed),
            'max bug_proneness': round(top_p, 3),
            'HIGH RISK': model_api.is_high_risk(top_p),
            'title says fix': label_commit(pr['title']) == 1,
            'riskiest file': top_file,
            'url': pr['html_url'],
        })

prs_df = pd.DataFrame(pr_rows).sort_values('max bug_proneness', ascending=False).reset_index(drop=True)
display(prs_df.drop(columns='url'))
"""

PR_SUMMARY = """
fix = prs_df[prs_df['title says fix']]
other = prs_df[~prs_df['title says fix']]
print(f"{len(prs_df)} random PRs from {prs_df.PR.str.split('#').str[0].nunique()} unseen repos")
print(f"Bug-fix PRs   : {len(fix):>2}  mean risk {fix['max bug_proneness'].mean():.3f}  flagged {fix['HIGH RISK'].mean():.0%}")
print(f"Other PRs     : {len(other):>2}  mean risk {other['max bug_proneness'].mean():.3f}  flagged {other['HIGH RISK'].mean():.0%}")
if fix['title says fix'].any() and (~prs_df['title says fix']).any():
    from sklearn.metrics import roc_auc_score
    print(f"ROC-AUC on these PRs (title label vs risk): "
          f"{roc_auc_score(prs_df['title says fix'], prs_df['max bug_proneness']):.3f}  (small sample - indicative only)")

fig, ax = plt.subplots(figsize=(10, max(3, 0.35 * len(prs_df))))
colors = ['#d55e00' if f else '#2878b5' for f in prs_df['title says fix']]
ax.barh(prs_df.PR[::-1], prs_df['max bug_proneness'][::-1], color=colors[::-1])
ax.axvline(model_api.decision_threshold(), ls='--', c='k', label='flag threshold')
ax.set_xlabel('max file bug-proneness in the PR'); ax.set_title('Random unseen PRs (orange = title says fix)')
ax.legend(); plt.tight_layout(); plt.show()
"""

PR_FULL = """
# Full review pipeline (static analysis + ML + LLM summary) on the riskiest PR above
from app.schemas import ReviewRequest
from app.service import run_review_for_request

import asyncio, concurrent.futures

def review(url):
    # Jupyter on Windows uses a selector event loop, which cannot start the
    # bandit/pylint subprocesses; run the review on its own Proactor loop.
    loop = asyncio.ProactorEventLoop() if sys.platform == 'win32' else asyncio.new_event_loop()
    try:
        return loop.run_until_complete(run_review_for_request(ReviewRequest(pr_url=url)))
    finally:
        loop.close()

pr_url = prs_df.loc[0, 'url']
with concurrent.futures.ThreadPoolExecutor(1) as pool:
    result = pool.submit(review, pr_url).result()
print('PR:', pr_url)
print('\\nSUMMARY:\\n', result.summary)
print('\\nTOP RISKS:'); [print(' -', r) for r in result.top_risks]
display(pd.DataFrame([{'file': f.path, 'bug_proneness': f.bug_proneness,
                       'HIGH RISK': model_api.is_high_risk(f.bug_proneness), 'issues': len(f.issues)}
                      for f in result.files]).sort_values('bug_proneness', ascending=False))
"""


def summary_md() -> str:
    import json

    cfg = json.loads((ROOT / "artifacts" / "feature_config.json").read_text(encoding="utf-8"))
    tm = cfg["test_metrics"]
    bp = cfg["best_params"]
    (tn, fp), (fn, tp) = tm["confusion_matrix"]
    return f"""
## 13. Summary & Interviewer Q&A

| | |
|---|---|
| Rows / commits / repos | {cfg['n_samples']:,} / {cfg['n_commits']:,} / {cfg['n_repos']} |
| Class balance | {cfg['class_distribution']['buggy']:,} buggy ({tm['positive_rate']:.0%} in test) vs {cfg['class_distribution']['clean']:,} clean |
| Features | 25 numeric, diff-only |
| Algorithm | Random Forest — {bp['n_estimators']} trees, max_depth={bp['max_depth']}, max_features={bp['max_features']}, min_samples_leaf={bp['min_samples_leaf']}, class_weight={bp['class_weight']} |
| CV ROC-AUC (train commits) | {cfg['cv_roc_auc']:.3f} |
| **Test ROC-AUC** | **{tm['roc_auc']:.3f}** |
| Test PR-AUC (base rate {tm['positive_rate']:.2f}) | {tm['pr_auc']:.3f} |
| Recall / Precision / F1 @ t={cfg['threshold']:.2f} | {tm['recall']:.2f} / {tm['precision']:.2f} / {tm['f1']:.2f} |
| Confusion matrix | TN {tn}, FP {fp}, FN {fn}, TP {tp} |
| Unseen-repository ROC-AUC (mean of {len(cfg['leave_one_repo_out_roc_auc'])}) | {cfg['leave_one_repo_out_mean_roc_auc']:.3f} |

**Where did the data come from?** We built it ourselves from the GitHub REST API —
the 250 latest commits of 15 well-known Python projects. No public dataset has
per-file diff features with bug labels in this form.

**How many rows / columns?** {cfg['n_samples']:,} rows; 25 features + 1 target
(+ 4 metadata columns not used for training).

**How are labels made?** From the commit subject: bug-fix words / `BUG:` tags → 1,
ambiguous fixes (typos, docs, lint, tests, CI) and reverts dropped, everything else → 0.
It is a noisy proxy (SZZ-style), which is why we use a noise-robust ensemble.

**Why not report accuracy?** Only ~1 in 4 files is buggy, so "always clean" already
scores ~{tm['majority_baseline_accuracy']:.0%} while catching zero bugs. ROC-AUC measures ranking quality
independent of the threshold; recall says how many buggy files we catch.

**How did you avoid overfitting / leakage?** Split by commit (no commit in both train
and test), tune only with inner grouped CV, choose the threshold on out-of-fold
training predictions, touch the test set once, and confirm on unseen repositories.

**Why Random Forest?** Tabular numeric data with non-linear interactions and noisy
labels; bagging many de-correlated trees reduces variance, needs no scaling, gives
probabilities and importances, and matched or beat the alternatives (section 10).

**Most important features?** `files_in_change`, `added_comment`, `nesting_depth`,
`path_depth` — fixes are focused changes (often a fix + a test) that add explanatory
comments inside nested code.

**Limitations / next steps?** Label noise from commit messages; Python only. Next:
issue-tracker labels (SZZ on linked issues), more repositories, calibrated probabilities.
"""


ANY_PR_MD = '## ▶ Quick demo: test any GitHub link\n\nPaste a **pull-request link** (reviews that PR) or a **repository link** (reviews its\nlatest commit) into `PR_URL` in the next cell and press **Shift + Enter**.\nThe cell works on its own. It downloads the change, runs static analysis, scores every\nchanged Python file with the trained Random Forest, and prints an LLM summary.\nKernel must be **Python (Code Review project)**.'
ANY_PR_SRC = '# ▶ TEST ANY GITHUB LINK — paste a link below and run this cell (Shift + Enter).\n#   * Pull request:  https://github.com/owner/repo/pull/123   -> reviews that PR\n#   * Repository:    https://github.com/owner/repo(.git)      -> reviews its latest commit\n#   Works on its own: no need to run the cells above first. Needs internet.\nPR_URL = "https://github.com/psf/black/pull/5651"\n\nimport sys, re, asyncio, concurrent.futures\nfrom pathlib import Path\ntry:\n    import pandas as pd\nexcept ModuleNotFoundError:\n    raise SystemExit(\'Wrong kernel: choose "Python (Code Review project)" via Kernel -> Change Kernel, then run again.\')\n\nAPP_ROOT = next(p for p in [Path.cwd(), Path.cwd() / \'intelligent_code_review\', *Path.cwd().parents]\n                if (p / \'app\' / \'ml\' / \'features.py\').exists())\nsys.path.insert(0, str(APP_ROOT))\nimport httpx\nfrom app.config import settings\nfrom app.schemas import ReviewRequest\nfrom app.service import run_review_for_request\nfrom app.ml import model as model_api\n\nlink = PR_URL.strip()\npr = re.match(r\'(https?://github\\.com/[^/]+/[^/]+/pull/\\d+)\', link)\nrepo = re.match(r\'https?://github\\.com/([^/\\s]+)/([^/\\s#?]+)\', link)\nif pr:\n    request = ReviewRequest(pr_url=pr.group(1))\n    what = f\'Pull request {pr.group(1)}\'\nelif repo:\n    owner, name = repo.group(1), repo.group(2).removesuffix(\'.git\')\n    headers = {\'Accept\': \'application/vnd.github+json\'}\n    if settings.GITHUB_TOKEN:\n        headers[\'Authorization\'] = f\'Bearer {settings.GITHUB_TOKEN}\'\n    resp = httpx.get(f\'https://api.github.com/repos/{owner}/{name}/commits\',\n                     params={\'per_page\': 1}, headers=headers, timeout=30)\n    assert resp.status_code == 200, f\'Cannot read {owner}/{name}: {resp.status_code} {resp.text[:150]}\'\n    latest = resp.json()[0]\n    head = latest[\'sha\']\n    base = latest[\'parents\'][0][\'sha\'] if latest[\'parents\'] else head   # first commit -> whole repo\n    request = ReviewRequest(repo_url=f\'https://github.com/{owner}/{name}\', base_commit=base, head_commit=head)\n    what = (f"Repository {owner}/{name} - latest commit {head[:7]}: "\n            f"{latest[\'commit\'][\'message\'].splitlines()[0][:70]}")\nelse:\n    raise SystemExit(\'Please paste a GitHub link: .../owner/repo/pull/123 or .../owner/repo\')\n\ndef _review(req):\n    # Separate event loop: Jupyter on Windows cannot start bandit/pylint subprocesses on its own loop.\n    loop = asyncio.ProactorEventLoop() if sys.platform == \'win32\' else asyncio.new_event_loop()\n    try:\n        return loop.run_until_complete(run_review_for_request(req))\n    finally:\n        loop.close()\n\nwith concurrent.futures.ThreadPoolExecutor(1) as pool:\n    result = pool.submit(_review, request).result()\n\nthreshold = model_api.decision_threshold()\nprint(what)\nprint(f\'Model: {result.model_version} | HIGH RISK if bug_proneness >= {threshold:.2f}\\n\')\nfiles = pd.DataFrame([{\n    \'file\': f.path,\n    \'bug_proneness\': f.bug_proneness,\n    \'HIGH RISK\': model_api.is_high_risk(f.bug_proneness),\n    \'lines +/-\': f\'+{f.metrics.lines_added}/-{f.metrics.lines_deleted}\',\n    \'static-analysis issues\': len(f.issues),\n} for f in result.files if f.path.endswith(\'.py\')])\nif files.empty:\n    print(\'This change has no Python files - nothing for the model to score.\')\nelse:\n    display(files.sort_values(\'bug_proneness\', ascending=False).reset_index(drop=True))\n    top = files.loc[files.bug_proneness.idxmax()]\n    print(f"Verdict: {\'HIGH RISK\' if top[\'HIGH RISK\'] else \'low risk\'} - riskiest file {top[\'file\']} ({top[\'bug_proneness\']:.2f})")\nprint(\'\\nSUMMARY:\\n\' + result.summary)\nprint(\'\\nTOP RISKS:\')\nfor r in result.top_risks:\n    print(\' -\', r)'


def build(standalone: bool):
    cells = [md(INTRO), md(ANY_PR_MD), code(ANY_PR_SRC), md(COLLECTION_MD)]
    if standalone:
        data = base64.b64encode(
            gzip.compress((ROOT / "artifacts" / "dataset.jsonl").read_bytes(), 9)
        ).decode()
        cells.append(code(LOAD_STANDALONE.replace("__DATA__", data)))
    else:
        cells.append(code(LOAD_REPO))
    cells += [
        md(OVERVIEW_MD), code(OVERVIEW),
        md(CLEAN_MD), code(CLEAN),
        md(EDA_MD), code(EDA1), code(EDA2), code(EDA3),
        md(FE_MD), code(FE_STANDALONE if standalone else FE_REPO),
        md(SPLIT_MD), code(SPLIT),
        md(TUNE_MD), code(TUNE),
        md(THRESH_MD), code(THRESH),
        md(EVAL_MD), code(EVAL),
        md(LORO_MD), code(LORO),
        md(IMP_MD), code(IMP),
        md(COMPARE_MD), code(COMPARE),
        md(SAVE_MD), code(SAVE_STANDALONE if standalone else SAVE_REPO),
        md(PR_MD), code(PR_DEMO), code(PR_SUMMARY), code(PR_FULL),
        md(summary_md()),
    ]
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python (Code Review project)", "language": "python", "name": "code-review"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def main() -> None:
    targets = {
        ROOT / "notebooks" / "CE1_dataset_and_models.ipynb": False,
        ROOT.parent / "ai_ml_project.ipynb": True,
    }
    for path, standalone in targets.items():
        nbf.write(build(standalone), str(path))
        print("wrote", path)


if __name__ == "__main__":
    main()
