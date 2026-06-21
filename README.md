# Credit Risk Predictor

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/flask-3.0+-green.svg)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)

A machine learning-powered credit risk assessment tool that predicts loan default probability using Lending Club data. This project provides a complete pipeline from data exploration to model deployment with an interactive web interface.

## Overview

Credit Risk Predictor analyzes borrower financial and credit characteristics to estimate the likelihood of loan default. The system uses historical Lending Club loan data (~1.3M records) to train multiple models, automatically selects the best performer, and serves predictions through a production-ready Flask web application.

**Model Performance (Best: Logistic Regression)**
- ROC-AUC: 0.738 | F1: 0.45 | Precision: 0.34 | Recall: 0.68 | Accuracy: 0.66

## Demo

### Live Prediction
Enter borrower information to receive an instant default probability assessment with risk categorization:
- **Low Risk** (0-25%): Strong repayment likelihood
- **Moderate Risk** (25-50%): Typical risk profile
- **Elevated Risk** (50-75%): Caution advised
- **High Risk** (75-100%): Significant default risk

## Features

- 📊 **Complete EDA Pipeline** - Automated data cleaning, missing value imputation, and feature analysis
- 🤖 **Multi-Model Training** - Logistic Regression, Random Forest, Extra Trees, and XGBoost comparison
- 🎯 **Automatic Model Selection** - Best model based on ROC-AUC automatically deployed
- 🌐 **Production Web UI** - Beautiful, responsive interface with real-time feedback
- 📈 **Feature Importance Analysis** - Identifies key risk factors: FICO score, loan grade, DTI ratio
- 🛡️ **Smart Input Validation** - Auto-fallback to defaults, range warnings, and smart date parsing
- 📱 **Mobile Responsive** - Works on desktop and mobile devices

## Project Structure

```
credit-risk-predictor/
├── Credit_Master.ipynb           # Interactive Jupyter notebook version
├── eda_credit_risk.py            # EDA pipeline (data cleaning & analysis)
├── train_credit_models.py        # Model training script
├── webapp/
│   ├── app.py                  # Flask application
│   ├── input_schema.json         # Form field definitions
│   ├── requirements.txt          # Python dependencies
│   ├── templates/
│   │   └── index.html          # Web UI template
│   └── static/
│       └── style.css           # Styling
├── archive/
│   └── accepted_2007_to_2018Q4.csv.gz  # Original dataset
├── latest_eda_results/           # Generated EDA outputs
│   ├── clean_lendingclub_dataset.csv
│   ├── feature_relevance_ranking.csv
│   └── *.png                   # Visualizations
└── latest_trained_models/        # Trained model artifacts
    ├── best_model_*.pkl
    ├── model_metrics.json
    └── training_run_info.json
```

## Quick Start

### 1. Run the Web Application

```bash
cd webapp
python3 -m pip install -r requirements.txt
python3 app.py
```

Open http://127.0.0.1:5001 in your browser.

### 2. Retrain Models (Optional)

```bash
# Run EDA first to generate clean dataset
python3 eda_credit_risk.py --max-rows 300000

# Train models
python3 train_credit_models.py --max-rows 200000
```

## Input Parameters

| Category | Field | Description |
|----------|-------|-------------|
| Loan Details | loan_amnt | Requested principal amount (USD) |
| | term | Repayment period (36 or 60 months) |
| | int_rate | Annual interest rate (%) |
| | purpose | Loan purpose (debt consolidation, home improvement, etc.) |
| Borrower Profile | annual_inc | Annual income (USD) |
| | emp_length | Employment length (years) |
| | home_ownership | Housing status (MORTGAGE, RENT, OWN, ANY) |
| Credit Health | fico_range_low/high | FICO score band |
| | dti | Debt-to-income ratio (%) |
| | delinq_2yrs | Recent delinquencies count |
| Risk Grade | grade/sub_grade | Lending Club assigned grade |

## Technical Details

### Model Architecture

Each model uses a scikit-learn Pipeline:
- **Preprocessing**: One-hot encoding for categoricals, median imputation for numerics
- **Algorithms**: 
  - Logistic Regression (linear baseline)
  - Random Forest (220 trees, balanced subsample)
  - Extra Trees (260 trees, balanced subsample)
  - XGBoost (optional, 250 estimators)

### Key Features

1. **Class Imbalance Handling**: Uses `class_weight="balanced"` and stratified sampling
2. **Leakage Prevention**: Drops payment-related columns that would overfit
3. **FICO Average**: Computes `(fico_low + fico_high) / 2` as derived feature
4. **Date-Based Term**: Calculates loan term from custom start/end dates

### API Endpoint

```python
# POST / sends form data and returns rendered prediction
# Input: Form fields matching input_schema.json
# Output: Default probability + risk band
```

## Dataset

- **Source**: Lending Club accepted loans (2007-2018 Q4)
- **Records**: 1,345,310 cleaned loan records
- **Target**: Binary default (Charged Off = 1, Fully Paid = 0)
- **Default Rate**: ~19.96% (class imbalance handled)

## Requirements

```txt
Flask>=3.0,<4.0
joblib>=1.3
pandas>=2.0
scikit-learn>=1.3
xgboost>=2.0
matplotlib
seaborn
numpy
```

## Development

### Run with Debug Mode
```bash
python3 app.py  # Debug enabled by default
```

### Test Predictions
```python
from app import MODEL, EXPECTED_COLUMNS
import pandas as pd

sample = pd.DataFrame([{field: value for field in EXPECTED_COLUMNS}])
prob = MODEL.predict_proba(sample)[0, 1]
```

## Security Note

The current implementation uses a development secret key. For production:
```python
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY")
```

## License

MIT License - See LICENSE file for details.

## Author

Final Year Project - Credit Risk Modeling with Machine Learning