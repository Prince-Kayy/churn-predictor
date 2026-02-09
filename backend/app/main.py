from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .model import (
    get_metadata,
    get_metrics,
    get_reference_profile,
    load_threshold,
    predict_label,
    predict_proba,
)
from .schemas import ChurnFeatures, PredictResponse

app = FastAPI(title="Churn Prediction API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: ChurnFeatures) -> PredictResponse:
    features = [
        payload.tenure_months,
        payload.monthly_charges,
        payload.total_charges,
        payload.contract_type,
        payload.internet_service,
        payload.tech_support,
        payload.online_security,
    ]
    proba = predict_proba(features)
    threshold = load_threshold()
    pred = predict_label(proba)
    return PredictResponse(
        churn_probability=round(proba, 4),
        churn_prediction=pred,
        decision_threshold=round(threshold, 4),
    )


@app.get("/metrics")
def metrics() -> dict:
    return get_metrics()


@app.get("/metadata")
def metadata() -> dict:
    return get_metadata()


@app.get("/reference-profile")
def reference_profile() -> dict:
    return get_reference_profile()
