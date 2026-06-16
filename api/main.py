import os
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, conlist

app = FastAPI(title="ML Pipeline MLOps API", version="1.0.0")

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")
SCALER_PATH = os.getenv("SCALER_PATH", "models/scaler.pkl")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


class PredictionRequest(BaseModel):
    features: conlist(float, min_length=30, max_length=30)


class PredictionResponse(BaseModel):
    prediction: int
    probability: float


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    features_array = np.array(request.features).reshape(1, -1)
    features_scaled = scaler.transform(features_array)
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][int(prediction)]
    return PredictionResponse(prediction=int(prediction), probability=float(probability))
