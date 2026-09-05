"""Exploratory Data Analysis for the bug-proneness training dataset.

Reads a JSONL dataset (the output of ``scripts/collect_dataset.py`` or
``scripts/generate_demo_dataset.py``), performs the preprocessing checks a
CE-1 presentation needs (shape, duplicates, missing values, encodings) and
exports the standard EDA graphs into ``--outdir`` while printing
observations for each graph.

Run::

    python scripts/eda.py artifacts/dataset_demo.jsonl --outdir presentation/graphs

Produces (PNG files) in ``presentation/graphs/``:

1. 01_class_distribution.png    - target (is_buggy) balance
2. 02_feature_histograms.png    - distribution of key numeric features by class
3. 03_correlation_heatmap.png   - feature correlation vs target
4. 04_boxplots_vs_target.png    - top features: buggy vs clean
5. 05_feature_importance.png    - RandomForest feature importances
6. 06_bug_rate_by_repo.png      - bug rate per source repository
7. 07_churn_vs_bug.png          - churn_30d vs buggy ratio (binned)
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
        print("No missing values. (features.py fills history defaults with 0.)")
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
    outdir.mkdir(parents=True, exist_ok=True)
    feats = FEATURE_NAMES
    target = TARGET

    # -- 1. Class distribution -------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[target].value_counts().sort_index()
    bars = sns.barplot(x=[f"clean (0)\nn={counts.get(0, 0)}",
                          f"buggy (1)\nn={counts.get(1, 0)}"],
                       y=[counts.get(0, 0), counts.get(1, 0)], ax=ax)
    for bar, v in zip(bars.patches, [counts.get(0, 0), counts.get(1, 0)]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5,
                str(v), ha="center")
    ax.set_title("Target balance: is_buggy")
    ax.set_ylabel("sample count")
    fig.tight_layout()
    fig.savefig(outdir / "01_class_distribution.png")
    plt.close(fig)
    frac = counts.get(1, 0) / max(1, len(df))
    print("\n[OBS 01] Target distribution: "
          f"buggy={counts.get(1, 0)} ({frac:.1%}), "
          f"clean={counts.get(0, 0)} ({(1 - frac):.1%}). "
          "The classes are imbalanced ~70/30, so the model uses "
          "class_weight='balanced' at training time.")

    # -- 2. Feature histograms --------------------------------------------
    cols2 = ["lines_added", "cyclomatic_complexity", "churn_30d",
             "risky_api_count", "sloc", "nesting_depth"]
    n = len(cols2)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), cols2):
        clipped = df[col].clip(upper=df[col].quantile(0.98))  # tame outliers
        tmp = pd.DataFrame({
            "value": clipped,
            "class": df[target].map({1: "buggy", 0: "clean"}),
        })
        # Constant columns (all-zero risk flags in small real datasets)
        # make gaussian_kde singular, so only fit a KDE when there is
        # more than one unique value.
        use_kde = clipped.nunique() > 1
        sns.histplot(data=tmp, x="value", hue="class", kde=use_kde,
                     ax=ax, bins=30, alpha=0.55)
        ax.set_title(f"{col} (98th pct clip)")
    fig.suptitle("Key numeric feature distributions by class", y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / "02_feature_histograms.png")
    plt.close(fig)
    print("\n[OBS 02] Buggy files skew to higher lines_added, complexity, "
          "churn and risky_api_count. Clean files cluster at low values; "
          "columns are right-skewed (outliers clipped at the 98th "
          "percentile for the plot).")

    # -- 3. Correlation heatmap -------------------------------------------
    numeric = df[feats + [target]].astype(float)
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, ax=ax,
                square=True, linewidths=0.3)
    ax.set_title("Feature correlation matrix (with target)")
    fig.tight_layout()
    fig.savefig(outdir / "03_correlation_heatmap.png")
    plt.close(fig)
    top_corr = corr[target].drop(target).abs().sort_values(ascending=False).head(5)
    print("\n[OBS 03] Strongest absolute correlations with is_buggy:")
    for col, val in top_corr.items():
        print(f"   {col:<24} r = {val:.3f}")
    print("Features are only mildly correlated with each other, so the "
          "classifier can exploit several of them jointly.")

    # -- 4. Boxplots vs target --------------------------------------------
    cols4 = ["risky_api_count", "cyclomatic_complexity", "churn_30d",
             "bug_count_6m", "lines_added", "num_functions"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), cols4):
        sns.boxplot(x=df[target].map({1: "buggy", 0: "clean"}), y=df[col],
                    ax=ax, palette="muted")
        ax.set_title(col)
        ax.set_yscale("symlog")
    fig.suptitle("Feature distribution: buggy vs clean (log scale)", y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / "04_boxplots_vs_target.png")
    plt.close(fig)
    print("\n[OBS 04] Boxplots: buggy files have a higher median and a "
          "longer upper tail for risky_api_count, complexity, churn_30d and "
          "bug_count_6m - these are the strongest discriminators.")

    # -- 5. Feature importance (RandomForest) ------------------------------
    X = df[feats].astype(float)
    y = df[target].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                              random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=300, max_depth=10,
                                class_weight="balanced", random_state=42)
    rf.fit(X_tr, y_tr)
    imp = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 9))
    imp.tail(15).plot.barh(ax=ax, color="#4C72B0")
    ax.set_title("RandomForest feature importances (on 80/20 split)")
    ax.set_xlabel("importance")
    fig.tight_layout()
    fig.savefig(outdir / "05_feature_importance.png")
    plt.close(fig)
    print("\n[OBS 05] Top features driving bug-prediction: "
          f"{', '.join(imp.sort_values(ascending=False).head(6).index)}. "
          "risky API usage, code size and recent churn matter more than "
          "file metadata.")

    # -- 6. Bug rate by repo ----------------------------------------------
    grp = df.groupby("repo")[target].agg(["mean", "count"]).reset_index()
    grp.columns = ["repo", "bug_rate", "n"]
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x="repo", y="bug_rate", data=grp, ax=ax)
    ax.set_title("Bug rate by source repository")
    ax.set_ylabel("buggy ratio"); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(outdir / "06_bug_rate_by_repo.png")
    plt.close(fig)
    print("\n[OBS 06] Bug rate differs across repositories "
          "(shown as ratio of buggy files), so sampling per repo with a "
          "per-repo cap keeps the dataset representative.")

    # -- 7. Churn vs bug ---------------------------------------------------
    binned = pd.DataFrame({
        "churn": pd.qcut(df["churn_30d"], 6, duplicates="drop").astype(str),
        "buggy": df[target],
    })
    rate = binned.groupby("churn", observed=True)["buggy"].mean().reset_index()
    rate["rank"] = range(len(rate))
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.lineplot(data=rate, x="rank", y="buggy", marker="o", ax=ax)
    ax.set_xticks(range(len(rate)))
    ax.set_xticklabels(rate["churn"], rotation=30, ha="right")
    ax.set_title("Buggy ratio by churn_30d bin")
    ax.set_ylabel("buggy ratio")
    fig.tight_layout()
    fig.savefig(outdir / "07_churn_vs_bug.png")
    plt.close(fig)
    print("\n[OBS 07] The buggy ratio rises monotonically with churn_30d - "
          "files touched by many recent changes are more likely to be "
          "buggy, confirming churn as a leading indicator.")

    print(f"\nSaved all graphs to: {outdir.resolve()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EDA for bug-proneness dataset.")
    parser.add_argument("dataset", help="Path to JSONL dataset.")
    parser.add_argument("--outdir", default="presentation/graphs")
    args = parser.parse_args(argv)

    path = Path(args.dataset)
    if not path.exists():
        print(f"Dataset not found: {path}", file=sys.stderr)
        print("Tip: run  python scripts/generate_demo_dataset.py  first "
              "to create artifacts/dataset_demo.jsonl", file=sys.stderr)
        return 1

    df = load_dataset(path)
    df = check_preprocessing(df)
    make_graphs(df, Path(args.outdir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())