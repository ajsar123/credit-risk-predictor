#!/usr/bin/env python3
"""EDA pipeline for Lending Club credit risk modeling.

This script:
1) Loads the accepted loans dataset from Archive/archive.
2) Builds a binary default target from loan_status.
3) Cleans and imputes features.
4) Produces summary tables/plots.
5) Identifies relevant columns for downstream model and Flask app inputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier


TARGET_STATUSES = ["Fully Paid", "Charged Off"]
BASE_COLUMNS = [
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "open_acc",
    "revol_bal",
    "revol_util",
    "total_acc",
    "loan_status",
]

LEAKAGE_COLUMNS = [
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
]


sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Credit risk EDA for loan default prediction")
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Optional project root path. By default, script directory is used.",
    )
    parser.add_argument(
        "--sample-n",
        type=int,
        default=None,
        help="Optional number of rows to sample after loading",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=300000,
        help="Maximum rows to load for EDA (default: 300000)",
    )
    parser.add_argument(
        "--model-max-rows",
        type=int,
        default=120000,
        help="Maximum rows to use in feature ranking model (default: 120000)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--trees",
        type=int,
        default=120,
        help="Number of trees for RandomForest feature ranking (default: 120)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip image generation and only export CSV/TXT outputs",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eda_outputs",
        help="Directory to save EDA outputs",
    )
    return parser.parse_args()


def find_archive_dir(project_root: Path) -> Path:
    candidates = [project_root / "Archive", project_root / "archive"]
    for path in candidates:
        if path.exists() and path.is_dir():
            return path
    raise FileNotFoundError("Could not find Archive/archive directory under project root")


def find_accepted_dataset(archive_dir: Path) -> Path:
    candidates = [
        archive_dir / "accepted_2007_to_2018q4.csv" / "accepted_2007_to_2018Q4.csv",
        archive_dir / "accepted_2007_to_2018Q4.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find accepted dataset .csv inside archive folder")


def clean_percent_column(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace("%", "", regex=False), errors="coerce")


def parse_term(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.extract(r"(\d+)")[0], errors="coerce")


def parse_emp_length(series: pd.Series) -> pd.Series:
    extracted = series.astype(str).str.extract(r"(\d+)")[0]
    return pd.to_numeric(extracted, errors="coerce")


def safe_read_csv(path: Path, usecols: Iterable[str], max_rows: int | None = None) -> pd.DataFrame:
    usecols_list = list(usecols)

    if max_rows is not None and max_rows > 0:
        chunks = []
        loaded = 0
        for chunk in pd.read_csv(path, usecols=usecols_list, low_memory=False, chunksize=100000):
            remaining = max_rows - loaded
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk.iloc[:remaining].copy()
            chunks.append(chunk)
            loaded += len(chunk)
            if loaded >= max_rows:
                break
        if not chunks:
            return pd.DataFrame(columns=usecols_list)
        return pd.concat(chunks, ignore_index=True)

    return pd.read_csv(path, usecols=usecols_list, low_memory=False)


def stratified_sample(df: pd.DataFrame, target_col: str, max_rows: int, random_state: int) -> pd.DataFrame:
    if max_rows <= 0 or len(df) <= max_rows:
        return df

    sampled_parts = []
    for cls, part in df.groupby(target_col):
        cls_rows = int(round(max_rows * (len(part) / len(df))))
        cls_rows = max(1, min(cls_rows, len(part)))
        sampled_parts.append(part.sample(n=cls_rows, random_state=random_state))

    sampled = pd.concat(sampled_parts, ignore_index=True)
    if len(sampled) > max_rows:
        sampled = sampled.sample(n=max_rows, random_state=random_state).reset_index(drop=True)
    return sampled


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = df.select_dtypes(include=np.number).columns
    cat_cols = df.select_dtypes(include="object").columns

    if len(num_cols) > 0:
        df[num_cols] = df[num_cols].fillna(df[num_cols].median(numeric_only=True))

    for col in cat_cols:
        mode_series = df[col].mode(dropna=True)
        fill_value = mode_series.iloc[0] if not mode_series.empty else "Unknown"
        df[col] = df[col].fillna(fill_value)

    return df


def summarize_dataset(df: pd.DataFrame, output_dir: Path) -> None:
    missing = (df.isna().mean().sort_values(ascending=False) * 100).rename("missing_pct")
    missing.to_csv(output_dir / "missing_percentage.csv")

    describe_num = df.describe(include=[np.number]).T
    describe_num.to_csv(output_dir / "numeric_summary.csv")

    target_dist = df["default"].value_counts(normalize=True).rename("ratio")
    target_dist.to_csv(output_dir / "target_distribution.csv")

    with (output_dir / "dataset_info.txt").open("w", encoding="utf-8") as f:
        f.write(f"Shape: {df.shape}\n")
        f.write("\nColumns:\n")
        for col in df.columns:
            f.write(f"- {col}\n")


def create_plots(df: pd.DataFrame, output_dir: Path) -> None:
    plot_df = df
    if len(df) > 80000:
        plot_df = df.sample(n=80000, random_state=42).reset_index(drop=True)

    plt.figure()
    sns.countplot(x="default", data=plot_df)
    plt.title("Loan Default Distribution")
    plt.xlabel("Default (1 = Charged Off)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_dir / "default_distribution.png", dpi=150)
    plt.close()

    if "loan_amnt" in plot_df.columns:
        plt.figure()
        sns.histplot(plot_df["loan_amnt"], bins=40, kde=True)
        plt.title("Loan Amount Distribution")
        plt.xlabel("Loan Amount")
        plt.tight_layout()
        plt.savefig(output_dir / "loan_amount_distribution.png", dpi=150)
        plt.close()

    for feature in ["int_rate", "dti", "annual_inc", "installment"]:
        if feature in plot_df.columns:
            plt.figure()
            sns.boxplot(x="default", y=feature, data=plot_df)
            plt.title(f"{feature} vs Default")
            plt.tight_layout()
            plt.savefig(output_dir / f"boxplot_{feature}_vs_default.png", dpi=150)
            plt.close()

    numeric_cols = [
        c
        for c in [
            "loan_amnt",
            "int_rate",
            "annual_inc",
            "dti",
            "installment",
            "fico_range_low",
            "fico_range_high",
            "revol_bal",
            "total_acc",
            "default",
        ]
        if c in plot_df.columns
    ]

    if len(numeric_cols) > 2:
        corr_matrix = plot_df[numeric_cols].corr(numeric_only=True)
        plt.figure(figsize=(11, 8))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(output_dir / "correlation_heatmap.png", dpi=150)
        plt.close()


def rank_relevant_features(
    df: pd.DataFrame,
    random_state: int,
    output_dir: Path,
    model_max_rows: int,
    trees: int,
) -> pd.DataFrame:
    model_df = stratified_sample(df, target_col="default", max_rows=model_max_rows, random_state=random_state)
    feature_df = model_df.drop(columns=["default"])

    # Convert categoricals to one-hot and aggregate importances back to original columns.
    x_encoded = pd.get_dummies(feature_df, drop_first=True, dtype=float, prefix_sep="__")
    y = model_df["default"].astype(int)

    model = RandomForestClassifier(
        n_estimators=trees,
        random_state=random_state,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )
    model.fit(x_encoded, y)

    dummy_importance = pd.Series(model.feature_importances_, index=x_encoded.columns)

    aggregated = {}
    for col, score in dummy_importance.items():
        base = col.split("__")[0]
        aggregated[base] = aggregated.get(base, 0.0) + float(score)

    importance_df = (
        pd.DataFrame({"feature": list(aggregated.keys()), "rf_importance": list(aggregated.values())})
        .sort_values("rf_importance", ascending=False)
        .reset_index(drop=True)
    )

    numeric_signal = {}
    for col in feature_df.select_dtypes(include=np.number).columns:
        corr = model_df[[col, "default"]].corr(numeric_only=True).iloc[0, 1]
        numeric_signal[col] = abs(corr) if pd.notna(corr) else 0.0

    importance_df["abs_corr_with_default"] = importance_df["feature"].map(numeric_signal).fillna(0.0)
    importance_df["combined_score"] = (
        0.8 * importance_df["rf_importance"] + 0.2 * importance_df["abs_corr_with_default"]
    )
    importance_df = importance_df.sort_values("combined_score", ascending=False).reset_index(drop=True)

    importance_df.to_csv(output_dir / "feature_relevance_ranking.csv", index=False)

    top_features = importance_df.head(15)["feature"].tolist()
    pd.DataFrame({"recommended_feature": top_features}).to_csv(
        output_dir / "recommended_features_top15.csv", index=False
    )

    return importance_df


def main() -> None:
    args = parse_args()
    if args.project_root:
        project_root = Path(args.project_root).resolve()
    else:
        project_root = Path(__file__).resolve().parent
    output_dir = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    archive_dir = find_archive_dir(project_root)
    accepted_path = find_accepted_dataset(archive_dir)

    print(f"Using archive directory: {archive_dir}")
    print(f"Loading dataset: {accepted_path}")

    available_columns = pd.read_csv(accepted_path, nrows=1).columns.tolist()
    use_columns = [c for c in BASE_COLUMNS if c in available_columns]
    if "loan_status" not in use_columns:
        raise ValueError("loan_status column not found; cannot build default target")

    df = safe_read_csv(accepted_path, use_columns, max_rows=args.max_rows)

    leak_cols = [col for col in LEAKAGE_COLUMNS if col in df.columns]
    if leak_cols:
        df = df.drop(columns=leak_cols)

    df = df[df["loan_status"].isin(TARGET_STATUSES)].copy()
    df["default"] = (df["loan_status"] == "Charged Off").astype(int)
    df = df.drop(columns=["loan_status"])

    if "int_rate" in df.columns:
        df["int_rate"] = clean_percent_column(df["int_rate"])
    if "revol_util" in df.columns:
        df["revol_util"] = clean_percent_column(df["revol_util"])
    if "term" in df.columns:
        df["term"] = parse_term(df["term"]).rename("term")
    if "emp_length" in df.columns:
        df["emp_length"] = parse_emp_length(df["emp_length"]).rename("emp_length")

    if {"fico_range_low", "fico_range_high"}.issubset(df.columns):
        df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2

    if args.sample_n is not None and args.sample_n > 0 and args.sample_n < len(df):
        df = df.sample(n=args.sample_n, random_state=args.random_state).reset_index(drop=True)
        print(f"Sampled rows: {len(df)}")

    df = impute_missing(df)

    summarize_dataset(df, output_dir)
    if not args.no_plots:
        create_plots(df, output_dir)

    relevance = rank_relevant_features(
        df,
        random_state=args.random_state,
        output_dir=output_dir,
        model_max_rows=args.model_max_rows,
        trees=args.trees,
    )

    cleaned_path = output_dir / "clean_lendingclub_dataset.csv"
    df.to_csv(cleaned_path, index=False)

    print("\nEDA completed successfully.")
    print(f"Clean dataset saved to: {cleaned_path}")
    print(f"Feature ranking saved to: {output_dir / 'feature_relevance_ranking.csv'}")
    print("\nTop recommended features:")
    print(relevance.head(15)[["feature", "combined_score"]])


if __name__ == "__main__":
    main()
