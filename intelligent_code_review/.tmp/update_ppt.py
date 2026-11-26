"""Update 'AIML PPT CE-1.pptx' to the Random Forest project, keeping its design."""
import copy
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

SRC, DST, GRAPHS = sys.argv[1], sys.argv[2], Path(sys.argv[3])
pr = Presentation(SRC)
S = pr.slides


def shape(slide, name):
    return next(s for s in slide.shapes if s.name == name)


def set_para(p, text, keep_runs=0):
    """Rewrite paragraph `p`. **x** segments copy the paragraph's bold run
    format, others its plain run format; the first `keep_runs` runs stay."""
    runs = list(p.runs)
    kept, rest = runs[:keep_runs], runs[keep_runs:]
    plain = next((r for r in rest if r.font.bold is not True), rest[0])
    bold = next((r for r in rest if r.font.bold is True), None)
    parts = text.split("**")
    if bold is None and len(parts) > 1:
        parts = ["".join(parts)]
    anchor = rest[-1]._r
    new = []
    for k, seg in enumerate(parts):
        if not seg:
            continue
        r = copy.deepcopy((bold if k % 2 else plain)._r)
        r.find(qn("a:t")).text = seg
        new.append(r)
    for r in new:
        anchor.addnext(r)
        anchor = r
    for r in rest:
        r._r.getparent().remove(r._r)
    for br in p._p.findall(qn("a:br")):
        p._p.remove(br)


def set_paras(tf, texts):
    """texts: {paragraph_index: text or (text, keep_runs)}"""
    paras = tf.paragraphs
    for i, t in texts.items():
        if isinstance(t, tuple):
            set_para(paras[i], *t)
        else:
            set_para(paras[i], t)


def picture(slide, path, left, top, width=None, height=None, name=None):
    pic = slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                                   Inches(width) if width else None,
                                   Inches(height) if height else None)
    if name:
        pic.name = name
    return pic


def fit(path, box_w, box_h):
    w, h = Image.open(path).size
    scale = min(box_w / w, box_h / h)
    return w * scale, h * scale


# ---- Slide 5: dataset ------------------------------------------------------
s = S[4]
set_paras(shape(s, "TextBox 1").text_frame, {
    0: ("GitHub REST API (public repos) — 250 latest commits of **15 Python projects**: fastapi, requests, flask, pydantic, django, pandas, scikit-learn, pip, mypy, ...", 2),
    1: ("one row per changed **Python file per commit**: **4,425 rows** from **1,699 commits**", 2),
    2: ("**JSONL** (artifacts/dataset.jsonl) — one JSON object per line", 2),
    3: ("**25** numeric **features** + 1 **target** is_buggy + 4 **metadata** (file_path, repo, commit_sha, message)", 2),
    4: ("25 × float64, 1 × int64 (target), 4 × object (meta)", 2),
})
p3 = shape(s, "TextBox 1").text_frame.paragraphs[3]
p3.runs[0].text = "Columns (30):"
table = shape(s, "Table 3").table
rows = [
    ("Diff size", "lines_added, lines_deleted, hunk_count, is_new_file, lines_ratio, files_in_change"),
    ("Path & security", "is_test_file, is_init_file, path_depth, risky_api_count"),
    ("Changed-line content", "added_if, added_try_except, added_raise, added_return, added_none_check, added_comment, added_def, added_import, deleted_if, deleted_def, deleted_comment"),
    ("Code structure", "cyclomatic_complexity, nesting_depth, num_functions, num_classes"),
]
for r_i, (g, f) in enumerate(rows, start=1):
    set_para(table.cell(r_i, 0).text_frame.paragraphs[0], g)
    set_para(table.cell(r_i, 1).text_frame.paragraphs[0], f)
set_paras(shape(s, "TextBox 4").text_frame, {
    0: (" commit subject with fix / bug / crash / regression / BUG: tag → is_buggy=1; typo, docs, lint, test-only fixes and reverts dropped; all other commits → is_buggy=0.", 2),
})

# ---- Slide 6: cleaning -----------------------------------------------------
set_paras(shape(S[5], "TextBox 1").text_frame, {
    0: "Only **Python files with changes** were included; deleted and binary files and merge commits were ignored, max 10 files per commit.",
    1: "**No duplicate data** was found (checked on commit + file), and ambiguous commit labels were dropped.",
    2: "File name, repository and commit ID are not model inputs; the commit ID is only used to **group the train/test split**.",
    3: "All data is in a **standard numerical format** so the model can process it directly.",
    4: "**Outliers were not removed** (trees are scale-independent); they were only clipped when drawing graphs.",
})

# ---- Slide 7: missing values -----------------------------------------------
set_paras(shape(S[6], "TextBox 1").text_frame, {
    0: "We checked all **30 columns** for missing values. ",
    1: "The dataset had **no missing values**, so no rows needed to be removed. ",
    2: "Every feature is computed from the diff itself; a pattern that does not occur is counted as **0, not missing**. ",
    3: "The **same feature code** runs in training and on live pull requests, so no value is unavailable at review time. ",
    4: "Finally, we checked the dataset again and confirmed that **all missing values were zero**.",
})

# ---- Slide 8: encoding -----------------------------------------------------
set_paras(shape(S[7], "TextBox 1").text_frame, {
    0: "All **25 features are numerical**, so no extra encoding was required. ",
    1: "Yes/No type features (is_new_file, is_test_file, is_init_file) were converted into **0 or 1 values**. ",
    2: "The target, **is_buggy**, is also represented as **0 or 1**. ",
    3: "The repository name was used only to **organize and evaluate the data**, not as a feature for the model. ",
    4: "Each commit contributes at most 10 files so that **one large commit does not dominate** the dataset.",
})

# ---- Slide 9: EDA charts ---------------------------------------------------
s = S[8]
title = shape(s, "TextBox 2")
w, h = fit(GRAPHS / "01_class_distribution.png", 5.0, 3.45)
picture(s, GRAPHS / "01_class_distribution.png", 0.3, 1.25, w, h, "Class distribution")
w2, h2 = fit(GRAPHS / "06_bug_rate_by_repo.png", 15.2 - (0.3 + w + 0.4), 3.45)
picture(s, GRAPHS / "06_bug_rate_by_repo.png", 0.3 + w + 0.4, 1.25, w2, h2, "Bug rate by repo")
w3, h3 = fit(GRAPHS / "07_bug_rate_by_change_size.png", 6.6, 3.3)
picture(s, GRAPHS / "07_bug_rate_by_change_size.png", 0.3, 4.9, w3, h3, "Bug rate vs change size")
box = s.shapes.add_textbox(Inches(0.3 + w3 + 0.4), Inches(4.95), Inches(15.2 - (0.3 + w3 + 0.4)), Inches(3.2))
box.name = "EDA observations"
tf = box.text_frame
tf.word_wrap = True
lines = [
    ("1,083 buggy (24.5%) vs 3,342 clean files", " — imbalanced, so class_weight='balanced' and ROC-AUC / F1 instead of accuracy."),
    ("Bug rate differs by project", " (psycopg 64% … boto3 0%) — model is also tested on unseen repos."),
    ("Bug fixes are focused changes:", " rate peaks at 2–3 files (fix + its test) and drops for large multi-file changes."),
    ("No single feature is decisive", " (|r| ≤ 0.15) — a non-linear multi-feature model is needed."),
]
for i, (b, rest) in enumerate(lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(6)
    r1 = p.add_run(); r1.text = b; r1.font.bold = True; r1.font.size = Pt(18); r1.font.name = "Times New Roman"
    r2 = p.add_run(); r2.text = rest; r2.font.size = Pt(18); r2.font.name = "Times New Roman"

# ---- Slide 10: feature engineering ----------------------------------------
set_paras(shape(S[9], "TextBox 1").text_frame, {
    0: "We engineered diff-only features such as **files in change, lines ratio, nesting depth, added if / try / raise / None checks / comments** and test-file flags. ",
    1: "The dataset contains **25 features** that are used as inputs for the model. ",
    2: "The target variable **is_buggy** shows whether the code is buggy (**0 = No, 1 = Yes**). ",
    3: "The data was divided into **80% training and 20% testing by commit**, so no commit appears in both sets. ",
    4: "All 25 features were kept; **files_in_change, added_comment, nesting_depth and path_depth** were the most important (permutation importance).",
})

# ---- Slide 11: screenshot --------------------------------------------------
s = S[10]
old = shape(s, "Picture 3")
left, top, bw, bh = old.left, old.top, old.width, old.height
old._element.getparent().remove(old._element)
img = GRAPHS / "10_preprocessed_sample.png"
w, h = fit(img, bw / 914400, bh / 914400)
pic = s.shapes.add_picture(str(img), left, Emu(int(top + (bh - Inches(h)) / 2)), Inches(w), Inches(h))
pic.name = "Picture 3"

# ---- New slide: model & results (same style as the content slides) --------
src = S[8]
new = pr.slides.add_slide(src.slide_layout)
for sp in list(new.shapes):
    sp._element.getparent().remove(sp._element)
for name in ("Google Shape;107;p26", "TextBox 2"):
    new.shapes._spTree.append(copy.deepcopy(shape(src, name)._element))
t = shape(new, "TextBox 2").text_frame.paragraphs[0]
t.runs[0].text = "MODEL TRAINING & RESULTS (RANDOM FOREST)"
for r in t.runs[1:]:
    r.text = ""
w, h = fit(GRAPHS / "08_confusion_matrix.png", 4.4, 3.85)
picture(new, GRAPHS / "08_confusion_matrix.png", 0.3, 1.25, w, h, "Confusion matrix")
w2, h2 = fit(GRAPHS / "09_roc_pr_curves.png", 15.3 - (0.3 + w + 0.4), 3.85)
picture(new, GRAPHS / "09_roc_pr_curves.png", 0.3 + w + 0.4, 1.25, w2, h2, "ROC and PR curves")
box = new.shapes.add_textbox(Inches(0.3), Inches(5.25), Inches(15.0), Inches(3.0))
box.name = "Results"
tf = box.text_frame
tf.word_wrap = True
lines = [
    ("Model: ", "Random Forest, 800 trees, max_depth 8, max_features log2, class_weight balanced — tuned by randomized search with grouped 5-fold CV."),
    ("No leakage: ", "train/test split by commit (random split would inflate ROC-AUC 0.727 → 0.794); threshold 0.48 chosen on training data only."),
    ("Test results: ", "ROC-AUC 0.751, PR-AUC 0.531 (base rate 0.24), recall 0.68, precision 0.38, F1 0.49."),
    ("Unseen repositories: ", "mean ROC-AUC 0.712. Beat Logistic Regression (0.710) and Gradient Boosting (0.744) in CV."),
    ("Live test: ", "10 random merged PRs from 5 unseen projects — both bug-fix PRs flagged high risk, release/docs PRs scored lowest."),
]
for i, (b, rest) in enumerate(lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(4)
    r1 = p.add_run(); r1.text = b; r1.font.bold = True; r1.font.size = Pt(18); r1.font.name = "Times New Roman"
    r2 = p.add_run(); r2.text = rest; r2.font.size = Pt(18); r2.font.name = "Times New Roman"
# move the new slide right after slide 10 (feature engineering)
ids = pr.slides._sldIdLst
el = ids[-1]
ids.remove(el)
ids.insert(10, el)

# ---- Conclusion (now slide 13) --------------------------------------------
concl = S[12]
set_paras(shape(concl, "TextBox 3").text_frame, {
    0: "We built a **complete pipeline** for the Intelligent Code Review Assistant, from collecting GitHub code changes to analyzing them and scoring every changed file.",
    1: "We used **real GitHub data** from 15 Python projects, with **4,425 samples and 25 features**. The tuned Random Forest reached **ROC-AUC 0.751** on unseen commits and catches 68% of buggy files.",
    2: "Our analysis showed that **focused changes, nesting depth, added comments and file location** are useful indicators of bug-fix code.",
    3: "The dataset was properly cleaned, with **no missing values or duplicate issues**, and evaluated without train/test leakage.",
    4: "The complete project is **runnable and tested**, including the API, CLI, Jupyter notebook and **39 passing tests**.",
})

# ---- Planning & future scope (now slide 14) --------------------------------
fut = S[13]
set_paras(shape(fut, "TextBox 2").text_frame, {
    1: "Use **issue-tracker labels** (linked bug reports) instead of commit-message labels. ",
    2: "Collect **more repositories** and add history features from cloned repos. ",
    3: "**Calibrate probabilities** and tune the flag threshold per repository. ",
    4: "Show **HIGH RISK files** directly in GitHub PR comments and checks. ",
})

pr.save(DST)
print("saved", DST)
