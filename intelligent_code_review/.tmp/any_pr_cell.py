# ▶ TEST ANY GITHUB LINK — paste a link below and run this cell (Shift + Enter).
#   * Pull request:  https://github.com/owner/repo/pull/123   -> reviews that PR
#   * Repository:    https://github.com/owner/repo(.git)      -> reviews its latest commit
#   Works on its own: no need to run the cells above first. Needs internet.
PR_URL = "https://github.com/psf/black/pull/5651"

import sys, re, asyncio, concurrent.futures
from pathlib import Path
try:
    import pandas as pd
except ModuleNotFoundError:
    raise SystemExit('Wrong kernel: choose "Python (Code Review project)" via Kernel -> Change Kernel, then run again.')

APP_ROOT = next(p for p in [Path.cwd(), Path.cwd() / 'intelligent_code_review', *Path.cwd().parents]
                if (p / 'app' / 'ml' / 'features.py').exists())
sys.path.insert(0, str(APP_ROOT))
import httpx
from app.config import settings
from app.schemas import ReviewRequest
from app.service import run_review_for_request
from app.ml import model as model_api

link = PR_URL.strip()
pr = re.match(r'(https?://github\.com/[^/]+/[^/]+/pull/\d+)', link)
repo = re.match(r'https?://github\.com/([^/\s]+)/([^/\s#?]+)', link)
if pr:
    request = ReviewRequest(pr_url=pr.group(1))
    what = f'Pull request {pr.group(1)}'
elif repo:
    owner, name = repo.group(1), repo.group(2).removesuffix('.git')
    headers = {'Accept': 'application/vnd.github+json'}
    if settings.GITHUB_TOKEN:
        headers['Authorization'] = f'Bearer {settings.GITHUB_TOKEN}'
    resp = httpx.get(f'https://api.github.com/repos/{owner}/{name}/commits',
                     params={'per_page': 1}, headers=headers, timeout=30)
    assert resp.status_code == 200, f'Cannot read {owner}/{name}: {resp.status_code} {resp.text[:150]}'
    latest = resp.json()[0]
    head = latest['sha']
    base = latest['parents'][0]['sha'] if latest['parents'] else head   # first commit -> whole repo
    request = ReviewRequest(repo_url=f'https://github.com/{owner}/{name}', base_commit=base, head_commit=head)
    what = (f"Repository {owner}/{name} - latest commit {head[:7]}: "
            f"{latest['commit']['message'].splitlines()[0][:70]}")
else:
    raise SystemExit('Please paste a GitHub link: .../owner/repo/pull/123 or .../owner/repo')

def _review(req):
    # Separate event loop: Jupyter on Windows cannot start bandit/pylint subprocesses on its own loop.
    loop = asyncio.ProactorEventLoop() if sys.platform == 'win32' else asyncio.new_event_loop()
    try:
        return loop.run_until_complete(run_review_for_request(req))
    finally:
        loop.close()

with concurrent.futures.ThreadPoolExecutor(1) as pool:
    result = pool.submit(_review, request).result()

threshold = model_api.decision_threshold()
print(what)
print(f'Model: {result.model_version} | HIGH RISK if bug_proneness >= {threshold:.2f}\n')
files = pd.DataFrame([{
    'file': f.path,
    'bug_proneness': f.bug_proneness,
    'HIGH RISK': model_api.is_high_risk(f.bug_proneness),
    'lines +/-': f'+{f.metrics.lines_added}/-{f.metrics.lines_deleted}',
    'static-analysis issues': len(f.issues),
} for f in result.files if f.path.endswith('.py')])
if files.empty:
    print('This change has no Python files - nothing for the model to score.')
else:
    display(files.sort_values('bug_proneness', ascending=False).reset_index(drop=True))
    top = files.loc[files.bug_proneness.idxmax()]
    print(f"Verdict: {'HIGH RISK' if top['HIGH RISK'] else 'low risk'} - riskiest file {top['file']} ({top['bug_proneness']:.2f})")
print('\nSUMMARY:\n' + result.summary)
print('\nTOP RISKS:')
for r in result.top_risks:
    print(' -', r)
