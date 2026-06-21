#!/usr/bin/env python3
"""Train multiple credit-risk models from cleaned Lending Club dataset.

Outputs:
- One .pkl artifact per trained model (pipeline includes preprocessing/vectorization).
- metrics.csv and metrics.json with model performance.
- best_model_<MODEL_NAME>.pkl for deployment use.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ML models for loan default prediction")
    # use the --data-path default value as the folder name of EDA results...
    parser.add_argument(
        "--data-path",
        type=str,
        default="latest_eda_results/clean_lendingclub_dataset.csv",
        help="Path to cleaned dataset CSV",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="default",
        help="Target column in cleaned dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="trained_models",
        help="Directory to save model artifacts and metrics",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data reserved for validation",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=200000,
        help="Optional cap on rows used for training (default: 200000)",
    )
    return parser.parse_args()


def build_preprocessors(numeric_cols: List[str], categorical_cols: List[str]) -> Tuple[ColumnTransformer, ColumnTransformer]:
    numeric_linear = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    numeric_tree = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])

    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    pre_linear = ColumnTransformer(
        transformers=[
            ("num", numeric_linear, numeric_cols),
            ("cat", categorical, categorical_cols),
        ]
    )

    pre_tree = ColumnTransformer(
        transformers=[
            ("num", numeric_tree, numeric_cols),
            ("cat", categorical, categorical_cols),
        ]
    )

    return pre_linear, pre_tree


def build_models(random_state: int, pos_weight: float) -> Dict[str, object]:
    models: Dict[str, object] = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            n_jobs=None,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=220,
            random_state=random_state,
            class_weight="balanced_subsample",
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=260,
            random_state=random_state,
            class_weight="balanced_subsample",
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBClassifier  # type: ignore

        models["xgboost"] = XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.07,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="auc",
            random_state=random_state,
            n_jobs=-1,
            scale_pos_weight=pos_weight,
        )
    except Exception:
        # Optional dependency; training proceeds without XGBoost if unavailable.
        pass

    return models


def evaluate_binary_model(model: Pipeline, x_valid: pd.DataFrame, y_valid: pd.Series) -> Dict[str, float]:
    y_pred = model.predict(x_valid)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(x_valid)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(x_valid)
    else:
        y_score = y_pred

    return {
        "roc_auc": float(roc_auc_score(y_valid, y_score)),
        "f1": float(f1_score(y_valid, y_pred, zero_division=0)),
        "precision": float(precision_score(y_valid, y_pred, zero_division=0)),
        "recall": float(recall_score(y_valid, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_valid, y_pred)),
    }


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    data_path = (project_root / args.data_path).resolve()
    output_dir = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Clean dataset not found at: {data_path}")

    print(f"Loading cleaned data from: {data_path}")
    df = pd.read_csv(data_path, low_memory=False)

    if args.target_col not in df.columns:
        raise ValueError(f"Target column '{args.target_col}' not found in dataset")

    if args.max_rows and args.max_rows > 0 and len(df) > args.max_rows:
        df = df.sample(n=args.max_rows, random_state=args.random_state).reset_index(drop=True)
        print(f"Using sampled rows for training: {len(df)}")

    y = df[args.target_col].astype(int)
    x = df.drop(columns=[args.target_col])

    numeric_cols = x.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = x.select_dtypes(exclude=np.number).columns.tolist()

    pre_linear, pre_tree = build_preprocessors(numeric_cols, categorical_cols)

    x_train, x_valid, y_train, y_valid = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    pos = int(y_train.sum())
    neg = int((1 - y_train).sum())
    pos_weight = float(neg / max(pos, 1))

    models = build_models(args.random_state, pos_weight)

    metrics_rows = []
    trained_paths = {}

    for model_name, estimator in models.items():
        print(f"Training: {model_name}")

        preprocessor = pre_linear if model_name == "logistic_regression" else pre_tree
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

        pipeline.fit(x_train, y_train)
        scores = evaluate_binary_model(pipeline, x_valid, y_valid)

        model_path = output_dir / f"{model_name}.pkl"
        joblib.dump(pipeline, model_path)

        trained_paths[model_name] = str(model_path)
        metrics_rows.append({"model": model_name, **scores})

    metrics_df = pd.DataFrame(metrics_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    metrics_csv = output_dir / "model_metrics.csv"
    metrics_json = output_dir / "model_metrics.json"
    metrics_df.to_csv(metrics_csv, index=False)
    metrics_df.to_json(metrics_json, orient="records", indent=2)

    if metrics_df.empty:
        raise RuntimeError("No models were trained.")

    best_model_name = str(metrics_df.iloc[0]["model"])
    best_source = Path(trained_paths[best_model_name])
    best_dest = output_dir / f"best_model_{best_model_name}.pkl"

    if best_dest.exists():
        best_dest.unlink()
    shutil.copy2(best_source, best_dest)

    run_info = {
        "data_path": str(data_path),
        "rows_used": int(len(df)),
        "target_col": args.target_col,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "test_size": args.test_size,
        "random_state": args.random_state,
        "model_paths": {**trained_paths, "best_model": str(best_dest)},
        "best_model": best_model_name,
    }

    with (output_dir / "training_run_info.json").open("w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)

    print("\nTraining completed.")
    print(f"Metrics saved to: {metrics_csv}")
    print(f"Best model: {best_model_name}")
    print(f"Best model artifact: {best_dest}")


if __name__ == "__main__":
    main()
