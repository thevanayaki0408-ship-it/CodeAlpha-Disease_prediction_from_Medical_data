# CodeAlpha-Disease_prediction_from_Medical_data
# Disease Prediction - CodeAlpha ML Internship

## Overview

This repository implements a supervised machine learning pipeline to Predicts whether a breast tumor is **malignant** (`1`) or **benign** (`0`) from diagnostic measurements (`Breast_Cancer_dataset.csv`), comparing Logistic Regression, Random Forest, RBF SVM (and XGBoost if installed).

## Features & How It Works
- **Inputs:** Cell/tumor measurements (radius, texture, perimeter, area, smoothness, concavity, etc.) with `diagnosis` mapped to `1` (malignant) / `0` (benign) and empty/ID columns dropped.
- **Pipeline:** Median imputation + `StandardScaler` for numeric features (plus `OneHotEncoder` if categorical columns are present), trained on a stratified 80/20 split with class balancing.
- **Models Compared:** Logistic Regression, Random Forest, RBF SVM (and XGBoost if installed).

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
