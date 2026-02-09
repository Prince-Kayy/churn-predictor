import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .paths import (
    ARTIFACT_DIR,
    DATA_DIR,
    DATA_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    REFERENCE_PROFILE_PATH,
    THRESHOLD_PATH,
)
DATASET_URLS = [
    "https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "https://cdn.jsdelivr.net/gh/blastchar/telco-customer-churn@master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]


def download_csv(url: str) -> pd.DataFrame:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=20) as response:
        return pd.read_csv(response)


def load_dataset() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    errors: list[str] = []
    for url in DATASET_URLS:
        try:
            df = download_csv(url)
            df.to_csv(DATA_PATH, index=False)
            print(f"Downloaded dataset from {url}")
            return df
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url} -> {type(exc).__name__}: {exc}")

    error_message = "\n".join(errors)
    raise RuntimeError(
        "Could not download Telco churn dataset from any source.\n"
        f"Tried:\n{error_message}\n\n"
        f"Manual fallback: download the CSV and place it at:\n{DATA_PATH}"
    )


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    data = df.copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.dropna(subset=["TotalCharges"])

    contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
    internet_map = {"No": 0, "DSL": 1, "Fiber optic": 2}
    yes_no_map = {"No": 0, "Yes": 1}

    x = pd.DataFrame(
        {
            "tenure_months": data["tenure"].astype(int),
            "monthly_charges": data["MonthlyCharges"].astype(float),
            "total_charges": data["TotalCharges"].astype(float),
            "contract_type": data["Contract"].map(contract_map).astype(int),
            "internet_service": data["InternetService"].map(internet_map).astype(int),
            "tech_support": data["TechSupport"].map(yes_no_map).fillna(0).astype(int),
            "online_security": data["OnlineSecurity"].map(yes_no_map).fillna(0).astype(int),
        }
    )
    y = data["Churn"].map(yes_no_map).astype(int)
    return x, y


def build_metadata() -> dict:
    return {
        "model_name": "churn-logreg",
        "model_version": "1.0.0",
        "feature_columns": [
            "tenure_months",
            "monthly_charges",
            "total_charges",
            "contract_type",
            "internet_service",
            "tech_support",
            "online_security",
        ],
        "categorical_mappings": {
            "contract_type": {"Month-to-month": 0, "One year": 1, "Two year": 2},
            "internet_service": {"No": 0, "DSL": 1, "Fiber optic": 2},
            "binary": {"No": 0, "Yes": 1},
        },
        "label_mapping": {"No": 0, "Yes": 1},
        "artifact_files": {
            "model": MODEL_PATH.name,
            "metrics": METRICS_PATH.name,
            "threshold": THRESHOLD_PATH.name,
            "metadata": METADATA_PATH.name,
            "reference_profile": REFERENCE_PROFILE_PATH.name,
        },
    }


def build_reference_profile(x: pd.DataFrame, bins: int = 10) -> dict:
    profile: dict[str, dict] = {}
    for column in x.columns:
        series = x[column].astype(float)
        quantiles = {str(q): round(float(series.quantile(q)), 6) for q in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]}
        edges = np.unique(np.quantile(series, np.linspace(0, 1, bins + 1)))
        profile[column] = {
            "mean": round(float(series.mean()), 6),
            "std": round(float(series.std(ddof=0)), 6),
            "min": round(float(series.min()), 6),
            "max": round(float(series.max()), 6),
            "quantiles": quantiles,
            "psi_bin_edges": [round(float(v), 6) for v in edges.tolist()],
        }

    return {
        "version": "1.0.0",
        "feature_columns": list(x.columns),
        "rows": int(len(x)),
        "feature_stats": profile,
    }


def evaluate_at_threshold(
    y_true: pd.Series, y_proba: np.ndarray, threshold: float
) -> dict[str, float | dict[str, int]]:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "threshold": float(round(threshold, 4)),
        "accuracy": float(round(accuracy_score(y_true, y_pred), 4)),
        "precision": float(round(precision_score(y_true, y_pred, zero_division=0), 4)),
        "recall": float(round(recall_score(y_true, y_pred, zero_division=0), 4)),
        "f1": float(round(f1_score(y_true, y_pred, zero_division=0), 4)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def find_best_threshold(y_true: pd.Series, y_proba: np.ndarray) -> float:
    candidates = np.linspace(0.1, 0.9, 161)
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        y_pred = (y_proba >= threshold).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold


def train_and_save() -> None:
    df = load_dataset()
    x, y = preprocess(df)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=500)
    model.fit(x_train, y_train)

    y_proba = model.predict_proba(x_test)[:, 1]
    auc = float(round(roc_auc_score(y_test, y_proba), 4))
    best_threshold = find_best_threshold(y_test, y_proba)
    metrics_default = evaluate_at_threshold(y_test, y_proba, threshold=0.5)
    metrics_tuned = evaluate_at_threshold(y_test, y_proba, threshold=best_threshold)

    metrics_payload = {
        "model": "logistic_regression",
        "dataset_rows": int(len(df)),
        "test_size": 0.2,
        "roc_auc": auc,
        "default_threshold_metrics": metrics_default,
        "tuned_threshold_metrics": metrics_tuned,
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    THRESHOLD_PATH.write_text(
        json.dumps({"threshold": metrics_tuned["threshold"]}, indent=2), encoding="utf-8"
    )
    metadata = build_metadata()
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    reference_profile = build_reference_profile(x)
    REFERENCE_PROFILE_PATH.write_text(json.dumps(reference_profile, indent=2), encoding="utf-8")

    print(f"Model saved to {MODEL_PATH}")
    print(f"Validation ROC-AUC: {auc:.4f}")
    print("Default threshold (0.5):")
    print(
        f"  Accuracy={metrics_default['accuracy']:.4f}, "
        f"Precision={metrics_default['precision']:.4f}, "
        f"Recall={metrics_default['recall']:.4f}, F1={metrics_default['f1']:.4f}"
    )
    print(f"Tuned threshold ({metrics_tuned['threshold']:.4f}):")
    print(
        f"  Accuracy={metrics_tuned['accuracy']:.4f}, "
        f"Precision={metrics_tuned['precision']:.4f}, "
        f"Recall={metrics_tuned['recall']:.4f}, F1={metrics_tuned['f1']:.4f}"
    )
    print(f"Metrics saved to {METRICS_PATH}")
    print(f"Threshold saved to {THRESHOLD_PATH}")
    print(f"Metadata saved to {METADATA_PATH}")
    print(f"Reference profile saved to {REFERENCE_PROFILE_PATH}")


if __name__ == "__main__":
    train_and_save()
