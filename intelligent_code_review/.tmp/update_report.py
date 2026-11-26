"""Update AIML_CE1.docx text to the Random Forest project, keeping formatting."""
import copy
import sys

import docx
from docx.oxml.ns import qn

SRC, DST = sys.argv[1], sys.argv[2]
d = docx.Document(SRC)
P = d.paragraphs


def rpr(run):
    r = run._r.find(qn("w:rPr"))
    return str(r.xml) if r is not None else ""


def set_text(i, text, keep_runs=0):
    """Replace paragraph text. Segments wrapped in **...** reuse the paragraph's
    bold run formatting; everything else reuses its plain run formatting."""
    p = P[i]
    runs = p.runs[keep_runs:]
    plain = next((r for r in runs if r.bold is not True), runs[0])
    bold = next((r for r in runs if r.bold is True), None)
    parts = text.split("**")
    if bold is None and len(parts) > 1:
        parts = ["".join(parts)]
    anchor = runs[-1]._r
    new_runs = []
    for k, seg in enumerate(parts):
        if not seg:
            continue
        tmpl = bold if k % 2 == 1 else plain
        r = copy.deepcopy(tmpl._r)
        for t in r.findall(qn("w:t")):
            r.remove(t)
        t = r.makeelement(qn("w:t"), {})
        t.text = seg
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        r.append(t)
        new_runs.append(r)
    for r in new_runs:
        anchor.addnext(r)
        anchor = r
    for r in runs:
        r._r.getparent().remove(r._r)


TEXT = {
    33: "The **Intelligent Code Review Assistant** is designed to automate and improve this process by analyzing GitHub pull requests using static analysis, machine learning, and large language models (LLMs). The system parses pull request diffs, identifies security and quality issues using tools such as Bandit, Pylint, and Radon, and extracts features that describe the size, location, structure, and content of each code change. ",
    87: "The static-analysis component examines the changed source code using Bandit, Pylint, Radon, and custom AST-based detectors. These components identify potential security and quality issues. At the same time, the feature-engineering module extracts 25 numerical characteristics of each changed file directly from the diff. ",
    135: "Next, static-analysis tools examine the changed Python code. Security findings are converted into measurable features. The system also extracts size, path, structural, and changed-line content characteristics such as lines added, files touched by the change, nesting depth, and added guard clauses, exception handling, and comments. ",
    162: "The dataset is collected from public GitHub repositories using the **GitHub REST API**. The 250 most recent commits of 15 popular Python projects were examined: fastapi, requests, flask, pydantic, mypy, django, pandas, urllib3, click, pip, boto3, matplotlib, scikit-learn, ansible, and psycopg. Each dataset record represents one changed Python file associated with a commit. ",
    163: "The final dataset contains **4,425 rows from 1,699 commits**. Each commit is labelled from its subject line: bug-fix wording (fix, bug, crash, regression, broken, wrong, or a BUG: tag) gives is_buggy = 1, fixes to typos, documentation, lint, formatting, CI, or tests and reverts are dropped as ambiguous, and all other commits give is_buggy = 0. The data is stored in **JSONL format**, where each line represents a JSON object. ",
    182: "Data preprocessing is performed to ensure that the collected dataset is consistent and suitable for machine learning. The system keeps only Python files with changes, skips merge commits, and limits each commit to ten files so that very large commits do not dominate. Binary files and deleted files are excluded from the analysis. ",
    183: "Duplicate records are checked using the combination of file_path and commit_sha, and none were found. Metadata fields are not used as machine learning features; the commit identifier is used only to group rows so that files from one commit never appear in both the training and the testing data. ",
    184: "All features are numerical. Yes/no indicators such as is_new_file and is_test_file are represented using 0.0 and 1.0. Outliers are not removed because tree-based models are not affected by feature scale; clipping is applied only when generating visualizations so that extremely large values do not dominate the graphs. ",
    195: "Missing values cannot arise during feature extraction because every feature is computed directly from the diff text. A file without a particular pattern, for example no added if statements, simply receives a count of zero. ",
    197: "Because the same features are computed in the same way during training and when a live pull request is reviewed, the model never depends on information that is unavailable at review time. ",
    219: "The analysis found that the dataset contains more clean files than buggy files: **1,083 files were classified as buggy (24.5%)** and 3,342 as clean (75.5%). This imbalance was handled during model training using balanced class weighting, and the model is evaluated using ROC-AUC, recall, and F1 score rather than accuracy alone. ",
    220: "The analysis also showed that bug-fix changes are typically focused: the bug rate peaks for commits touching two or three Python files (a fix together with its test) and falls sharply for large multi-file changes. Feature-correlation analysis identified nesting_depth, lines_ratio, is_init_file, files_in_change, and is_test_file as the strongest correlations with the target, although no single feature is decisive. ",
    221: "Permutation-importance analysis on unseen test commits indicated that **files_in_change, added_comment, nesting_depth, path_depth, and added_import** were the most important drivers of the model. Bug rates also differ considerably between repositories, which is why the model was additionally tested on repositories it had never seen. ",
    263: "These features capture different dimensions of code risk. For example, files_in_change describes how focused a change is, nesting depth describes how deep inside the control flow the change happens, and added guard clauses, exception handling, and None checks are patterns that bug fixes frequently introduce. ",
    269: "The project uses a **Random Forest classifier**, an ensemble of decision trees trained on random samples of the data whose votes are averaged. The dataset is split **80/20 by commit**, so that files from one commit never appear in both training and testing data. Hyper-parameters were tuned using randomized search with grouped five-fold cross-validation, and the final model uses 800 trees with a maximum depth of 8 and balanced class weights. ",
    270: "The model analyzes the 25 extracted features and generates a probability value between **0 and 1**. A file is flagged as high risk when the probability exceeds 0.48, a threshold chosen to maximise the F1 score on training data. This probability can be used to prioritize manual review and focus developer attention on potentially risky files. ",
    392: "Testing covers important functionality such as diff parsing, feature extraction, commit labelling, static analysis, API operations, and review processing. The implementation has **39 passing tests**. The model was also tested on randomly selected merged pull requests from repositories that were not used for training. ",
    418: "The real dataset contains **4,425 samples and 25 features**. On unseen test commits the Random Forest achieved a **ROC-AUC of 0.751**, compared with 0.5 for random guessing, and correctly identified 68% of the buggy files (precision 0.38, F1 score 0.49). On repositories never seen during training the average ROC-AUC was 0.712. When tested on ten random pull requests from five unseen projects, both bug-fix pull requests were flagged as high risk, while release and documentation pull requests received the lowest scores. ",
    465: "Another limitation is the method used for generating bug labels. The current dataset uses commit-message patterns such as fix, bug, crash, regression, and similar terms to identify bug-fixing commits. This heuristic approach may incorrectly classify some commits because a commit message does not always accurately represent whether a particular file contains a bug. ",
    488: "The dataset-labeling process can also be improved by using issue-tracker labels instead of relying primarily on commit-message heuristics. Collecting more repositories and adding history-based features from cloned repositories could further improve the predictions. ",
    165: "25 numerical features ",
    167: "4 metadata fields ",
    168: "The metadata fields are file_path, repo, commit_sha, and message (the commit subject). The target variable is is_buggy, where 0 represents a clean file and 1 represents a buggy file. ",
    510: "The developed pipeline successfully covers the major stages of the proposed solution, including GitHub data collection, diff parsing, data preprocessing, feature engineering, exploratory analysis, machine learning, static analysis, and LLM-based summarization. The results show that the Random Forest model, trained on 4,425 samples with 25 features, achieved a ROC-AUC of 0.751 on unseen commits and 0.712 on unseen repositories.",
}

# Checks that we edit the paragraphs we expect.
assert "Feature Engineering" in P[151].text and "21 numerical" in P[151].text
assert "Diff Size Features" in P[238].text and "Historical Features" in P[258].text

for i, t in TEXT.items():
    set_text(i, t)

# 151: keep the bold label run, change only the description.
p151 = P[151]
for r in p151.runs:
    if "21 numerical" in r.text:
        r.text = r.text.replace("21 numerical", "25 numerical")

P[237].runs[0].text = "The project uses 25 features divided into several groups:"
for r in P[237].runs[1:]:
    r.text = ""

GROUPS = [
    (238, "Diff Size Features", ["lines_added", "lines_deleted", "hunk_count", "is_new_file", "lines_ratio", "files_in_change"]),
    (244, "Code Structure Features", ["cyclomatic_complexity", "nesting_depth", "num_functions", "num_classes"]),
    (251, "Path and Security Features", ["is_test_file", "is_init_file", "path_depth", "risky_api_count"]),
    (258, "Changed-Line Content Features", ["added_if", "added_try_except", "added_raise", "added_return",
                                            "added_none_check", "added_comment", "added_def", "added_import",
                                            "deleted_if", "deleted_def", "deleted_comment"]),
]
ends = [244, 251, 258, 263]
# Capture paragraph objects before mutating the tree.
plan = []
for (head, title, items), end in zip(GROUPS, ends):
    plan.append((P[head], title, items, [P[k] for k in range(head + 1, end)]))

for head_p, title, items, old in plan:
    set_runs = head_p.runs
    set_runs[0].text = title
    for r in set_runs[1:]:
        r.text = ""
    template = old[-1]._p
    # grow
    while len(old) < len(items):
        new = copy.deepcopy(template)
        old[-1]._p.addnext(new)
        old.append(docx.text.paragraph.Paragraph(new, head_p._parent))
    # shrink
    while len(old) > len(items):
        gone = old.pop()
        gone._p.getparent().remove(gone._p)
    for para, name in zip(old, items):
        runs = para.runs
        runs[0].text = name + " "
        for r in runs[1:]:
            r.text = ""

d.save(DST)
print("saved", DST)
