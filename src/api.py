import os
import time
from typing import List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import FEATURE_COLUMNS, FEATURE_LABELS, build_features
from src.privacy import sanitize_transaction
from src.train import train_and_evaluate

try:
    import shap

    HAS_SHAP = True
except Exception:
    shap = None
    HAS_SHAP = False

MODEL_PATH = os.getenv("MODEL_PATH", "models/fraud_model.joblib")
REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "0.45"))
BLOCK_THRESHOLD = float(os.getenv("BLOCK_THRESHOLD", "0.80"))

app = FastAPI(
    title="AIHack26-PS01 Real-Time UPI Fraud Detection Engine",
    description="CPU-first UPI fraud scoring API with explainable reason codes",
    version="1.0.0",
)


class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., example="UPI20261208001")
    sender_id: str = Field(..., example="user_a@okaxis")
    receiver_id: str = Field(..., example="merchant_x@ybl")
    step: int = Field(14, ge=1, description="Simulation hour step")
    type: str = Field("TRANSFER", example="TRANSFER")
    amount: float = Field(..., gt=0, example=48500.0)
    oldbalanceOrg: float = Field(..., ge=0, example=50000.0)
    newbalanceOrig: float = Field(..., ge=0, example=1500.0)
    oldbalanceDest: float = Field(0.0, ge=0, example=0.0)
    newbalanceDest: float = Field(0.0, ge=0, example=0.0)


class ReasonCode(BaseModel):
    feature: str
    description: str
    shap_impact: float
    value: float


class ScoringResponse(BaseModel):
    transaction_id: str
    sender_hash: str
    receiver_hash: str
    fraud_probability: float
    decision: str
    latency_ms: float
    explainer_mode: str
    top_reasons: List[ReasonCode]


def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
        train_and_evaluate(MODEL_PATH)
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    explainer = None
    mode = "lightgbm_contrib"

    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(model)
            mode = "shap_tree_explainer"
        except Exception:
            explainer = None
            mode = "lightgbm_contrib"

    return model, explainer, mode, artifact.get("metrics", {})


MODEL, EXPLAINER, EXPLAINER_MODE, METRICS = load_artifacts()


def decide_action(prob: float) -> str:
    if prob >= BLOCK_THRESHOLD:
        return "BLOCK"
    if prob >= REVIEW_THRESHOLD:
        return "REVIEW"
    return "ALLOW"


def compute_contributions(X: pd.DataFrame) -> np.ndarray:
    if EXPLAINER is not None:
        shap_vals = EXPLAINER.shap_values(X)
        if isinstance(shap_vals, list):
            return np.asarray(shap_vals[1][0], dtype=float)
        arr = np.asarray(shap_vals, dtype=float)
        if arr.ndim == 3:
            return arr[0, :, 1]
        return arr[0]

    contrib = MODEL.booster_.predict(X, pred_contrib=True)
    return np.asarray(contrib[0, :-1], dtype=float)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model": "LightGBM",
        "explainer": EXPLAINER_MODE,
        "thresholds": {"review": REVIEW_THRESHOLD, "block": BLOCK_THRESHOLD},
        "metrics": METRICS,
    }


@app.post("/score", response_model=ScoringResponse)
def score_transaction(tx: TransactionRequest):
    t0 = time.perf_counter()
    raw_dict = tx.model_dump()
    safe_tx = sanitize_transaction(raw_dict)

    df = pd.DataFrame([raw_dict])
    X = build_features(df)

    prob = float(MODEL.predict_proba(X)[0, 1])
    decision = decide_action(prob)

    row_contrib = compute_contributions(X)
    top_idx = np.argsort(np.abs(row_contrib))[::-1][:3]
    reasons: List[ReasonCode] = []
    for idx in top_idx:
        feat = FEATURE_COLUMNS[int(idx)]
        reasons.append(
            ReasonCode(
                feature=feat,
                description=FEATURE_LABELS.get(feat, feat),
                shap_impact=round(float(row_contrib[int(idx)]), 4),
                value=round(float(X.iloc[0, int(idx)]), 4),
            )
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return ScoringResponse(
        transaction_id=tx.transaction_id,
        sender_hash=safe_tx["sender_hash"],
        receiver_hash=safe_tx["receiver_hash"],
        fraud_probability=round(prob, 4),
        decision=decision,
        latency_ms=latency_ms,
        explainer_mode=EXPLAINER_MODE,
        top_reasons=reasons,
    )