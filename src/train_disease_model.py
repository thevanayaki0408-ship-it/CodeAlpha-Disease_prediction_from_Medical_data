from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

def _normalize_target(series: pd.Series, col_name: str) -> pd.Series:
    as_str = series.astype(str).str.strip().str.lower()
    unique_vals = set(as_str.dropna().unique()) - {"nan", "none", ""}

    if unique_vals.issubset({"m", "b", "malignant", "benign"}):
        return pd.Series(np.where(as_str.isin(["m", "malignant"]), 1, 0), index=series.index)

    if col_name.lower() == "diagnosis" and ("m" in unique_vals or "b" in unique_vals):
        return pd.Series(np.where(as_str.str.startswith("m"), 1, 0), index=series.index)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() > 0 and set(numeric.dropna().unique()).issubset({0, 1}):
        return numeric.fillna(0).astype(int)

    return pd.Series(
        np.where(as_str.isin(["1", "yes", "true", "positive", "disease", "m", "malignant"]), 1, 0),
        index=series.index,
    )


def load_medical_dataset() -> tuple[pd.DataFrame, str]:
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if csv_files:
        df = pd.read_csv(csv_files[0])
        df = df.dropna(axis=1, how="all")
        unnamed_cols = [c for c in df.columns if c.lower().startswith("unnamed:")]
        if unnamed_cols:
            df = df.drop(columns=unnamed_cols)

        possible_targets = [
            "diagnosis",
            "target",
            "outcome",
            "Outcome",
            "HeartDisease",
            "heart_disease",
            "class",
            "Class",
            "disease",
        ]
        target_col = next((col for col in possible_targets if col in df.columns), None)
        if target_col is not None:
            df = df.dropna(subset=[target_col]).copy()
            mapped = _normalize_target(df[target_col], target_col)
            if mapped.nunique() < 2:
                sample_vals = df[target_col].value_counts(dropna=False).head(5).to_dict()
                raise ValueError(
                    f"Target column '{target_col}' only had 1 class after mapping. "
                    f"Raw value counts: {sample_vals}"
                )
            df[target_col] = mapped
            print(
                f"Loaded external dataset: {csv_files[0].name} "
                f"(target: '{target_col}', counts: {df[target_col].value_counts().to_dict()})"
            )
            return df, target_col
        print(
            f"Found {csv_files[0].name}, but no standard target column matched. Falling back to Breast Cancer dataset."
        )

    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame.copy()
    print("No external CSV in data/. Loaded UCI Breast Cancer Wisconsin dataset (target: 'target').")
    return df, "target"


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )


def get_models() -> dict:
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "SVM (RBF)": SVC(
            C=1.0,
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),
    }

    try:
        from xgboost import XGBClassifier  # type: ignore

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        )
        print("XGBoost detected: including XGBoost in comparison.")
    except ImportError:
        print("XGBoost not installed: running Logistic Regression, Random Forest, and SVM (RBF).")

    return models


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df, target_col = load_medical_dataset()

    drop_cols = [c for c in df.columns if c.lower() in {"id", "patient_id"} or c.lower().startswith("unnamed:")]
    X = df.drop(columns=drop_cols + [target_col], errors="ignore")
    y = df[target_col].astype(int)

    stratify_y = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_y
    )

    preprocessor = build_preprocessor(X_train)
    models = get_models()

    results = []
    fitted_pipelines = {}

    plt.figure(figsize=(8, 6))

    for name, clf in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        results.append(
            {
                "Model": name,
                "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
                "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
                "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            }
        )

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, y_prob):.3f})")

    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
    print("\n=== Medical Model Evaluation Comparison ===")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_pipe = fitted_pipelines[best_model_name]
    best_pred = best_pipe.predict(X_test)

    print(f"\nBest Model by ROC-AUC: {best_model_name}")
    print("Confusion Matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y_test, best_pred))
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, best_pred, digits=4))

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Disease Prediction — ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()

    roc_path = OUTPUT_DIR / "roc_curves.png"
    plt.savefig(roc_path, dpi=150)
    plt.close()

    model_path = OUTPUT_DIR / "best_disease_model.joblib"
    joblib.dump(best_pipe, model_path)
    results_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    print(f"\nSaved ROC plot to: {roc_path}")
    print(f"Saved best model to: {model_path}")
    print(f"Saved metrics table to: {OUTPUT_DIR / 'model_metrics.csv'}")


if __name__ == "__main__":
    main()
