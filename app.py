from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
model_store = {}


# Load the model once at FastAPI startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError("model.joblib not found. Run 'python train.py' first.")
    model_store["bundle"] = joblib.load(MODEL_PATH)
    yield
    model_store.clear()


app = FastAPI(
    title="Simple Iris ML API",
    version="1.0.0",
    lifespan=lifespan,
)


# Pydantic input schema with basic validation
class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0, le=15, example=5.1)
    sepal_width: float = Field(..., gt=0, le=15, example=3.5)
    petal_length: float = Field(..., gt=0, le=15, example=1.4)
    petal_width: float = Field(..., gt=0, le=15, example=0.2)


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str


@app.get("/")
def home():
    bundle = model_store.get("bundle")
    return {
        "status": "ok",
        "model_version": bundle["version"] if bundle else "not loaded",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures):
    bundle = model_store.get("bundle")
    if not bundle:
        raise HTTPException(status_code=503, detail="Model not loaded")

    pipeline = bundle["pipeline"]
    classes = bundle["classes"]

    row = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]]

    pred_index = int(pipeline.predict(row)[0])
    probs = pipeline.predict_proba(row)[0]

    return PredictionResponse(
        prediction=classes[pred_index],
        confidence=round(float(max(probs)), 4),
        probabilities={
            cls: round(float(p), 4) for cls, p in zip(classes, probs)
        },
        model_version=bundle["version"],
    )
