"""FastAPI: /predict, /health, /version, /metrics."""
import pandas as pd
from fastapi import FastAPI
from prometheus_client import make_asgi_app

from src.api.model_loader import load_artifacts
from src.api.schemas import PredictRequest, PredictResponse

VERSION = "0.1.0"
app = FastAPI(title="Parkinson UPDRS API", version=VERSION)
app.mount("/metrics", make_asgi_app())


@app.get("/health")
def health():
    load_artifacts()
    return {"status": "ok"}


@app.get("/version")
def version():
    return {"version": VERSION}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    art = load_artifacts()
    X = pd.DataFrame([request.model_dump(by_alias=True)])[art["features"]]
    out = {}
    for target in ("motor_UPDRS", "total_UPDRS"):
        bundle = art[target]
        value = float(bundle["model"].predict(X)[0])
        half = bundle["halfwidth"]
        out[target] = {"value": value, "lower": value - half, "upper": value + half}
    return out
