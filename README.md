# CodeAlpha-Disease_prediction_from_Medical_data
# Disease Prediction - CodeAlpha ML Internship
## Overview

Predicts whether a breast tumor is **malignant** (`1`) or **benign** (`0`) from diagnostic measurements (`Breast_Cancer_dataset.csv`), comparing Logistic Regression, Random Forest, RBF SVM (and XGBoost if installed).

## Structure
```text
CodeAlpha_DiseasePrediction/
├── data/
|   ├── Breast_Cancer_dataset.csv
├── outputs/
│   ├── best_disease_model.joblib
│   ├── model_metrics.csv
│   └── roc_curves.png
├── src/train_disease_model.py
├── README.md
└── requirements.txt
```

## Quick Start
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train_disease_model.py
```

## What It Evaluates
- **Precision, Recall, F1-Score, ROC-AUC** (with class balancing so high-risk cases aren't overlooked)
- Saved artifacts in `outputs/` for metric tables, ROC curves, and the top pipeline
