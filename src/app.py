from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "fraud_detector_v2.joblib"
BLOCK_THRESHOLD = 0.50
state: dict = {}


class TransactionRequest(BaseModel):
    Time: float = Field(..., ge=0.0)
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0.0)


class RiskFactor(BaseModel):
    feature: str
    value: float
    shap_contribution: float


class PredictionResponse(BaseModel):
    decision: Literal["APPROVE", "CHALLENGE_OTP", "BLOCK"]
    fraud_probability: float
    threshold_applied: float
    model_version: str
    risk_factors: list[RiskFactor]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact missing at {MODEL_PATH}")
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["model"]
    state["pipeline"] = pipeline
    state["fe"] = pipeline.named_steps["fe"]
    state["explainer"] = shap.TreeExplainer(pipeline.named_steps["clf"])
    state["threshold"] = float(artifact["threshold"])
    state["feature_names"] = list(artifact["feature_names"])
    state["version"] = str(artifact.get("version", "2.0.0"))
    yield
    state.clear()


app = FastAPI(title="Fraud Detection Inference Engine", version="2.0.0", lifespan=lifespan)


def extract_top_risk_factors(df_aligned: pd.DataFrame, top_k: int = 3) -> list[RiskFactor]:
    df_engineered = state["fe"].transform(df_aligned)
    raw_shap = state["explainer"].shap_values(df_engineered)
    shap_row = raw_shap[1][0] if isinstance(raw_shap, list) else raw_shap[0]

    feature_cols = list(df_engineered.columns)
    row_values = df_engineered.iloc[0].to_numpy()

    positive_indices = [i for i, val in enumerate(shap_row) if val > 0.0]
    ranked_indices = sorted(positive_indices, key=lambda i: shap_row[i], reverse=True)[:top_k]

    return [
        RiskFactor(
            feature=feature_cols[i],
            value=round(float(row_values[i]), 4),
            shap_contribution=round(float(shap_row[i]), 4),
        )
        for i in ranked_indices
    ]


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_version": state.get("version"),
        "threshold": state.get("threshold"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: TransactionRequest):
    if "pipeline" not in state:
        raise HTTPException(status_code=503, detail="Model not initialized")

    feature_names = state["feature_names"]
    df = pd.DataFrame([tx.model_dump()])[feature_names]

    prob = float(state["pipeline"].predict_proba(df)[0, 1])
    tau = state["threshold"]

    if prob >= BLOCK_THRESHOLD:
        decision = "BLOCK"
        risk_factors = extract_top_risk_factors(df)
    elif prob >= tau:
        decision = "CHALLENGE_OTP"
        risk_factors = extract_top_risk_factors(df)
    else:
        decision = "APPROVE"
        risk_factors = []

    return PredictionResponse(
        decision=decision,
        fraud_probability=round(prob, 6),
        threshold_applied=tau,
        model_version=state["version"],
        risk_factors=risk_factors,
    )