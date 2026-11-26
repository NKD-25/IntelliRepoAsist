# ▶ TEST ANY GITHUB PULL REQUEST — paste a PR link below and run this cell (Shift + Enter).
#   Works on its own: no need to run the cells above first. Needs internet.
PR_URL = "https://github.com/psf/black/pull/5651"

import sys, re, asyncio, concurrent.futures
from pathlib import Path
import pandas as pd

APP_ROOT = next(p for p in [Path.cwd(), Path.cwd() / 'intelligent_code_review', *Path.cwd().parents]
                if (p / 'app' / 'ml' / 'features.py').exists())
sys.path.insert(0, str(APP_ROOT))
from app.schemas import ReviewRequest
from app.service import run_review_for_request
from app.ml import model as model_api

# Accept links like .../pull/123/files, .../pull/123#discussion, ...?tab=x
m = re.match(r'(https://github\.com/[^/]+/[^/]+/pull/\d+)', PR_URL.strip())
assert m, 'Please paste a GitHub pull-request link like https://github.com/owner/repo/pull/123'
pr_url = m.group(1)

def _review(url):
    # Separate event loop: Jupyter on Windows cannot start bandit/pylint subprocesses on its own loop.
    loop = asyncio.ProactorEventLoop() if sys.platform == 'win32' else asyncio.new_event_loop()
    try:
        return loop.run_until_complete(run_review_for_request(ReviewRequest(pr_url=url)))
    finally:
        loop.close()

with concurrent.futures.ThreadPoolExecutor(1) as pool:
    result = pool.submit(_review, pr_url).result()

threshold = model_api.decision_threshold()
print(f'PR: {pr_url}')
print(f'Model: {result.model_version} | HIGH RISK if bug_proneness >= {threshold:.2f}\n')
files = pd.DataFrame([{
    'file': f.path,
    'bug_proneness': f.bug_proneness,
    'HIGH RISK': model_api.is_high_risk(f.bug_proneness),
    'lines +/-': f'+{f.metrics.lines_added}/-{f.metrics.lines_deleted}',
    'static-analysis issues': len(f.issues),
} for f in result.files if f.path.endswith('.py')])
if files.empty:
    print('This PR changes no Python files - nothing for the model to score.')
else:
    display(files.sort_values('bug_proneness', ascending=False).reset_index(drop=True))
    top = files.loc[files.bug_proneness.idxmax()]
    print(f"Verdict: {'HIGH RISK' if top['HIGH RISK'] else 'low risk'} - riskiest file {top['file']} ({top['bug_proneness']:.2f})")
print('\nSUMMARY:\n' + result.summary)
print('\nTOP RISKS:')
for r in result.top_risks:
    print(' -', r)
