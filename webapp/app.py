#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd
from flask import Flask, render_template, request


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
SCHEMA_PATH = APP_DIR / "input_schema.json"
PREFERRED_MODEL_DIR = REPO_ROOT / "latest_trained_models"
FALLBACK_MODEL_DIRS = [
    REPO_ROOT / "trained_models",
    REPO_ROOT / "trained_models_quick",
]


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def find_model_assets() -> Tuple[Path, Dict[str, Any], Path]:
    candidate_dirs = [PREFERRED_MODEL_DIR, *FALLBACK_MODEL_DIRS]

    for model_dir in candidate_dirs:
        info_path = model_dir / "training_run_info.json"
        if not info_path.exists():
            continue
        info = load_json(info_path)
        best_path = Path(info["model_paths"]["best_model"])
        if best_path.exists():
            return model_dir, info, best_path

    discovered = sorted(REPO_ROOT.glob("**/best_model_*.pkl"), key=lambda item: item.stat().st_mtime, reverse=True)
    if not discovered:
        raise FileNotFoundError("No best_model_*.pkl artifact found in the repository.")

    best_path = discovered[0]
    info_path = best_path.parent / "training_run_info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing training metadata next to best model: {best_path}")

    return best_path.parent, load_json(info_path), best_path


SCHEMA = load_json(SCHEMA_PATH)
MODEL_DIR, TRAINING_INFO, BEST_MODEL_PATH = find_model_assets()
MODEL = joblib.load(BEST_MODEL_PATH)
EXPECTED_COLUMNS = TRAINING_INFO["numeric_columns"] + TRAINING_INFO["categorical_columns"]
FIELD_MAP = {field["name"]: field for field in SCHEMA["fields"]}
GROUPS = []
for field in SCHEMA["fields"]:
    if field["group"] not in GROUPS:
        GROUPS.append(field["group"])


app = Flask(__name__)
app.config["SECRET_KEY"] = "credit-risk-webapp-dev-key"


def initial_form_values() -> Dict[str, Any]:
    return {field["name"]: field["default"] for field in SCHEMA["fields"]}


def derive_term_months(start_date_raw: str, end_date_raw: str) -> int | None:
    if not start_date_raw or not end_date_raw:
        return None

    start_date = pd.to_datetime(start_date_raw, errors="coerce")
    end_date = pd.to_datetime(end_date_raw, errors="coerce")
    if pd.isna(start_date) or pd.isna(end_date):
        return None

    if end_date <= start_date:
        return None

    months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
    if end_date.day > start_date.day:
        months += 1

    return max(1, int(months))


def parse_form(form_data: Dict[str, str]) -> Tuple[Dict[str, Any], List[str], List[str]]:
    values = initial_form_values()
    notes: List[str] = []
    warnings: List[str] = []

    for field in SCHEMA["fields"]:
        name = field["name"]
        raw_value = str(form_data.get(name, "")).strip()

        if raw_value == "":
            if field["type"] == "date":
                values[name] = ""
                continue
            notes.append(f"{field['label']} was blank, so the default value {field['default']} was used.")
            continue

        if field["type"] == "number":
            try:
                numeric_value = float(raw_value)
            except ValueError:
                notes.append(f"{field['label']} was invalid, so the default value {field['default']} was used.")
                continue

            if "min" in field and numeric_value < field["min"]:
                warnings.append(f"{field['label']} is below the historical range minimum of {field['min']}.")
            if "max" in field and numeric_value > field["max"]:
                warnings.append(f"{field['label']} is above the historical range maximum of {field['max']}.")

            if float(numeric_value).is_integer() and float(field.get("step", 1)).is_integer():
                values[name] = int(numeric_value)
            else:
                values[name] = numeric_value
        else:
            values[name] = raw_value

    derived_term = derive_term_months(values.get("loan_start_date", ""), values.get("loan_end_date", ""))
    if derived_term is not None:
        values["term"] = derived_term
        notes.append(f"Loan term was calculated from the provided dates as {derived_term} months.")
        if derived_term < 36 or derived_term > 60:
            warnings.append("Derived loan term is outside the model's common training range of 36 to 60 months.")
    elif values.get("loan_start_date") or values.get("loan_end_date"):
        warnings.append("Custom term dates were incomplete or invalid, so the selected loan term value was used instead.")

    low = float(values["fico_range_low"])
    high = float(values["fico_range_high"])
    if low > high:
        low, high = high, low
        values["fico_range_low"] = low
        values["fico_range_high"] = high
        notes.append("FICO low and high were swapped because the low score was greater than the high score.")

    values["fico_avg"] = (low + high) / 2.0
    return values, notes, warnings


def make_prediction(values: Dict[str, Any]) -> Dict[str, Any]:
    row = {column: values[column] for column in EXPECTED_COLUMNS}
    frame = pd.DataFrame([row])

    probability = float(MODEL.predict_proba(frame)[0, 1]) if hasattr(MODEL, "predict_proba") else float(MODEL.predict(frame)[0])
    prediction = int(probability >= 0.5)

    if probability < 0.25:
        risk_band = "Low"
        risk_css_class = "risk-low"
    elif probability < 0.5:
        risk_band = "Moderate"
        risk_css_class = "risk-moderate"
    elif probability < 0.75:
        risk_band = "Elevated"
        risk_css_class = "risk-elevated"
    else:
        risk_band = "High"
        risk_css_class = "risk-high"

    return {
        "default_probability": probability,
        "predicted_class": prediction,
        "risk_band": risk_band,
        "risk_css_class": risk_css_class,
    }


@app.route("/", methods=["GET", "POST"])
def index() -> str:
    values = initial_form_values()
    notes: List[str] = []
    warnings: List[str] = []
    prediction: Dict[str, Any] | None = None

    if request.method == "POST":
        values, notes, warnings = parse_form(request.form)
        prediction = make_prediction(values)

    grouped_fields = {group: [field for field in SCHEMA["fields"] if field["group"] == group] for group in GROUPS}

    return render_template(
        "index.html",
        app_title=SCHEMA["title"],
        groups=GROUPS,
        grouped_fields=grouped_fields,
        values=values,
        prediction=prediction,
        notes=notes,
        warnings=warnings,
        best_model_name=TRAINING_INFO["best_model"],
        best_model_path=str(BEST_MODEL_PATH.relative_to(REPO_ROOT)),
        derived_term=values.get("term"),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
