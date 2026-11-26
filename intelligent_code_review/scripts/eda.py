"""Exploratory Data Analysis for the bug-proneness training dataset.

Reads the JSONL dataset written by ``python -m app.ml.train``, performs the
preprocessing checks a CE-1 presentation needs (shape, duplicates, missing
values, encodings) and exports the standard EDA graphs into ``--outdir``
while printing observations for each graph.

Run::

    python scripts/eda.py artifacts/dataset.jsonl --outdir presentation/graphs

Produces (PNG files) in ``presentation/graphs/``:

1. 01_class_distribution.png      - target (is_buggy) balance
2. 02_feature_histograms.png      - key diff features by class
3. 03_correlation_heatmap.png     - feature correlation matrix
4. 04_boxplots_vs_target.png      - strongest features: buggy vs clean
5. 05_feature_importance.png      - Random Forest permutation importance
6. 06_bug_rate_by_repo.png        - bug rate per source repository
7. 07_bug_rate_by_change_size.png - bug rate vs files touched by the commit
8. 08_confusion_matrix.png        - tuned Random Forest on held-out test commits
9. 09_roc_pr_curves.png           - ROC and precision-recall curves (test)
10. 10_preprocessed_sample.png    - screenshot of the model-ready table
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # headless renderer (no GUI needed)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from app.ml.features import FEATURE_NAMES  # noqa: E402

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.bbox"] = "tight"

TARGET = "is_buggy"
META_COLS = ["file_path", "repo", "commit_sha"]


def load_dataset(path: Path) -> pd.DataFrame:
    """Read a JSONL dataset into a flat DataFrame."""
    records = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            flat = dict(record.get("features", {}))
            flat[TARGET] = int(record.get("is_buggy", 0))
            for col in META_COLS:
                flat[col] = record.get(col)
            records.append(flat)
    df = pd.DataFrame.from_records(records)
    if TARGET not in df.columns:
        raise ValueError(f"No '{TARGET}' column found in {path}")
    return df


def check_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """Print and apply the CE-1 preprocessing steps; return cleaned data."""
    print("=" * 70)
    print("1) DATASET OVERVIEW")
    print("=" * 70)
    print(f"Shape (rows x cols): {df.shape}")
    print("\nColumn data types:")
    print(df.dtypes.value_counts().to_string())

    print("\n" + "=" * 70)
    print("2) MISSING VALUES")
    print("=" * 70)
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("No missing values (every feature is computed from the diff).")
    else:
        print(missing.to_string())

    print("\n" + "=" * 70)
    print("3) DUPLICATES")
    print("=" * 70)
    dup_base = df.duplicated(subset=["file_path", "commit_sha"]).sum()
    full_dup = df.duplicated().sum()
    print(f"Exact duplicate rows: {full_dup}")
    print(f"Duplicate (file_path, commit_sha) rows: {dup_base}")
    if dup_base:
        print("Removing the (file_path, commit_sha) duplicates...")
        df = df.drop_duplicates(subset=["file_path", "commit_sha"], keep="first").reset_index(drop=True)

    print("\n" + "=" * 70)
    print("4) CATEGORICAL ENCODING")
    print("=" * 70)
    print(f"Features are already numeric (float). {META_COLS} are metadata, "
          "dropped before modeling (kept for grouping in EDA).")
    print(f"Target '{TARGET}' is binary integer: 0=clean, 1=buggy.")

    print("\n" + "=" * 70)
    print("5) FINAL PREPROCESSED SAMPLE (first 8 rows)")
    print("=" * 70)
    show = df[FEATURE_NAMES + [TARGET]].head(8)
    print(show.to_string(index=True))
    pd.set_option("display.max_columns", None)
    return df


def make_graphs(df: pd.DataFrame, outdir: Path) -> None:
    """Render all EDA graphs and print observations."""
    import shutil

    outdir.mkdir(parents=True, exist_ok=True)
    feats = FEATURE_NAMES
    target = TARGET
    label = df[target].map({0: "clean", 1: "buggy"})
    palette = {"clean": "#2878b5", "buggy": "#d55e00"}

    # -- 1. Class distribution -------------------------------------------
    counts = df[target].value_counts().sort_index()
    vals = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["clean (0)", "buggy (1)"], vals, color=[palette["clean"], palette["buggy"]])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:,}\n({v / len(df):.1%})", ha="center", va="bottom")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title("Class distribution (is_buggy)")
    ax.set_ylabel("files")
    fig.savefig(outdir / "01_class_distribution.png")
    plt.close(fig)
    print(f"\n[OBS 01] {vals[1]} buggy vs {vals[0]} clean files "
          f"({vals[1] / len(df):.1%} buggy) - imbalanced, so the model uses "
          "class_weight='balanced' and is judged by ROC-AUC / F1, not accuracy.")

    # -- 2. Histograms by class ------------------------------------------
    cols2 = ["lines_added", "files_in_change", "added_comment",
             "nesting_depth", "path_depth", "added_if"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), cols2):
        clipped = df[col].clip(upper=df[col].quantile(0.98))
        sns.histplot(x=clipped, hue=label, palette=palette, stat="density",
                     common_norm=False, bins=25, alpha=0.5, ax=ax)
        ax.set_title(f"{col} (98th pct clip)")
        ax.set_xlabel("")
    fig.suptitle("Key diff features by class (density)", y=1.01)
    fig.tight_layout()
    fig.savefig(outdir / "02_feature_histograms.png")
    plt.close(fig)
    print("\n[OBS 02] All size/count features are right-skewed (most changes are "
          "small), so plots clip at the 98th percentile; trees need no scaling.")

    # -- 3. Correlation heatmap ------------------------------------------
    corr = df[feats + [target]].corr(numeric_only=True).fillna(0)
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, square=True,
                cbar_kws={"shrink": 0.7})
    ax.set_title("Feature correlation matrix")
    fig.savefig(outdir / "03_correlation_heatmap.png")
    plt.close(fig)
    with_t = corr[target].drop(target).abs().sort_values(ascending=False)
    print("\n[OBS 03] Strongest |r| with is_buggy: " + ", ".join(
        f"{n} ({corr.loc[n, target]:+.2f})" for n in with_t.head(5).index)
        + ". No single feature is decisive, so a multi-feature model is needed.")

    # -- 4. Boxplots of the strongest features ---------------------------
    top = list(with_t.head(4).index)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, col in zip(axes, top):
        sns.boxplot(x=label, y=df[col].clip(upper=df[col].quantile(0.95)),
                    hue=label, palette=palette, legend=False, ax=ax,
                    order=["clean", "buggy"])
        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Strongest features: buggy vs clean (95th pct clip)", y=1.03)
    fig.tight_layout()
    fig.savefig(outdir / "04_boxplots_vs_target.png")
    plt.close(fig)

    # -- 5. Feature importance (the trained model's permutation importance)
    cfg_path = Path(__file__).resolve().parent.parent / "artifacts" / "feature_config.json"
    imp = None
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("feature_names") == feats and cfg.get("permutation_importance"):
            imp = pd.Series(cfg["permutation_importance"])
    if imp is None:
        from sklearn.inspection import permutation_importance
        X_tr, X_te, y_tr, y_te = train_test_split(
            df[feats], df[target], test_size=0.2, random_state=42, stratify=df[target])
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                    random_state=42, n_jobs=-1).fit(X_tr, y_tr)
        imp = pd.Series(permutation_importance(
            rf, X_te, y_te, scoring="roc_auc", random_state=42).importances_mean,
            index=feats)
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    imp.tail(15).plot.barh(ax=ax, color="#2878b5")
    ax.set_title("Random Forest - permutation importance (test commits)")
    ax.set_xlabel("drop in ROC-AUC when the feature is shuffled")
    fig.savefig(outdir / "05_feature_importance.png")
    plt.close(fig)
    print("\n[OBS 05] Top features: "
          + ", ".join(imp.sort_values(ascending=False).head(6).index))

    # -- 6. Bug rate by repo ----------------------------------------------
    grp = df.groupby("repo")[target].agg(["mean", "count"]).sort_values(
        "mean", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(grp.index, grp["mean"], color="#117733")
    for i, (m, n) in enumerate(zip(grp["mean"], grp["count"])):
        ax.text(i, m, f"n={n}", ha="center", va="bottom", fontsize=8)
    ax.axhline(df[target].mean(), color="k", ls="--", lw=1, label="overall")
    ax.set_title("Bug rate by source repository")
    ax.set_ylabel("buggy ratio")
    ax.tick_params(axis="x", rotation=40)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.legend()
    fig.savefig(outdir / "06_bug_rate_by_repo.png")
    plt.close(fig)
    print("\n[OBS 06] Bug rate differs a lot between projects (labelling "
          "conventions + project maturity), so we also test on unseen repos.")

    # -- 7. Bug rate vs size of the change ----------------------------------
    bins = pd.cut(df["files_in_change"], [0, 1, 2, 3, 5, 10, np.inf],
                  labels=["1", "2", "3", "4-5", "6-10", ">10"])
    rate = df.groupby(bins, observed=True)[target].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(len(rate)), rate["mean"], marker="o", color="#d55e00")
    ax.set_xticks(range(len(rate)))
    ax.set_xticklabels(rate.index)
    ax.set_xlabel("Python files touched by the same commit")
    ax.set_ylabel("buggy ratio")
    ax.set_title("Bug rate vs size of the change")
    fig.savefig(outdir / "07_bug_rate_by_change_size.png")
    plt.close(fig)
    print("\n[OBS 07] Fixes peak at 2-3 files (fix + its test); large "
          "multi-file changes are rarely fixes. Rate by files touched: " + ", ".join(
        f"{k}: {v:.0%}" for k, v in rate["mean"].items()))

    # -- 8/9. Model evaluation plots written by app.ml.train ---------------
    reports = cfg_path.parent / "reports"
    for src, dst in [("confusion_matrix.png", "08_confusion_matrix.png"),
                     ("roc_pr_curves.png", "09_roc_pr_curves.png")]:
        if (reports / src).exists():
            shutil.copy(reports / src, outdir / dst)

    # -- 10. Model-ready table screenshot -----------------------------------
    show = pd.concat([
        df[df[target] == 0].sample(6, random_state=7),
        df[df[target] == 1].sample(4, random_state=7),
    ]).sample(frac=1, random_state=7)[feats[:12] + [target]]
    fig, ax = plt.subplots(figsize=(16, 4.2))
    ax.axis("off")
    tbl = ax.table(cellText=show.astype(float).round(2).values,
                   colLabels=[c.replace("_", "_\n", 1) for c in show.columns],
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.6)
    for (r, _), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2878b5")
            cell.set_text_props(color="white", weight="bold")
    ax.set_title(f"Pre-processed dataset (10 sample rows of {len(df):,}, "
                 f"12 of {len(feats)} features + target)", pad=22)
    fig.savefig(outdir / "10_preprocessed_sample.png")
    plt.close(fig)

    print(f"\nSaved all graphs to: {outdir.resolve()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EDA for bug-proneness dataset.")
    parser.add_argument("dataset", help="Path to JSONL dataset.")
    parser.add_argument("--outdir", default="presentation/graphs")
    args = parser.parse_args(argv)

    path = Path(args.dataset)
    if not path.exists():
        print(f"Dataset not found: {path}", file=sys.stderr)
        print("Tip: run  python -m app.ml.train --repos ...  first", file=sys.stderr)
        return 1

    df = load_dataset(path)
    df = check_preprocessing(df)
    make_graphs(df, Path(args.outdir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())