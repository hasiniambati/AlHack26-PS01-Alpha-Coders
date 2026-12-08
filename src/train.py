import json
import os
import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from src.data import load_or_create_dataset
from src.features import build_features, FEATURE_COLUMNS


def train_and_evaluate(model_path: str = "models/fraud_model.joblib") -> dict:
    df = load_or_create_dataset()
    X = build_features(df)
    y = df["isFraud"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. Baseline Logistic Regression
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
    baseline.fit(X_train, y_train)
    base_probs = baseline.predict_proba(X_test)[:, 1]
    base_preds = (base_probs >= 0.5).astype(int)

    # 2. Primary CPU-optimized LightGBM Classifier
    scale_pos = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    model = lgb.LGBMClassifier(
        n_estimators=180,
        learning_rate=0.06,
        num_leaves=31,
        scale_pos_weight=scale_pos,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    lgb_probs = model.predict_proba(X_test)[:, 1]
    lgb_preds = (lgb_probs >= 0.45).astype(int)

    metrics = {
        "baseline": {
            "pr_auc": round(float(average_precision_score(y_test, base_probs)), 4),
            "recall": round(float(recall_score(y_test, base_preds)), 4),
            "precision": round(float(precision_score(y_test, base_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, base_preds, zero_division=0)), 4),
        },
        "lightgbm": {
            "pr_auc": round(float(average_precision_score(y_test, lgb_probs)), 4),
            "recall": round(float(recall_score(y_test, lgb_preds)), 4),
            "precision": round(float(precision_score(y_test, lgb_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, lgb_preds, zero_division=0)), 4),
        },
    }

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": metrics,
    }
    joblib.dump(artifact, model_path)
    with open("models/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    results = train_and_evaluate()
    print(json.dumps(results, indent=2))
