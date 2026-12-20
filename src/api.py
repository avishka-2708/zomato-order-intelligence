
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.eta_model = joblib.load(MODELS_DIR / "eta_pipeline.joblib")
    app.state.cancel_model = joblib.load(MODELS_DIR / "cancel_pipeline.joblib")
    yield


app = FastAPI(
    title="Zomato Order Intelligence API",
    version="1.0.0",
    lifespan=lifespan
)


class OrderInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    customer_id: str
    restaurant_id: str
    order_ts: str
    city: str
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(ge=0)
    weather: str
    payment_mode: str
    promo_used: int = Field(ge=0, le=1)
    is_value_outlier: int = Field(default=0, ge=0, le=1)


@app.get("/")
def root():
    return {"message": "Zomato Order Intelligence API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/info")
def info():
    return {
        "project": "Zomato Order Intelligence Platform",
        "models": ["ETA prediction", "Cancellation risk prediction"]
    }


@app.post("/predict/eta")
def predict_eta(order: OrderInput):
    data = pd.DataFrame([order.model_dump()])
    prediction = app.state.eta_model.predict(data)[0]
    return {"predicted_delivery_time_min": round(float(prediction), 2)}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderInput):
    data = pd.DataFrame([order.model_dump()])
    probability = app.state.cancel_model.predict_proba(data)[0][1]
    return {"cancellation_probability": round(float(probability), 6)}
