"""Local research demo. Inputs are engineered feature overrides."""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, FiniteFloat

app = FastAPI(title="RiskLens research sandbox")
artifact = Path("artifacts/model.joblib")


@lru_cache
def bundle():
    if not artifact.exists():
        raise HTTPException(503, "Train locally with python -m src.train")
    return joblib.load(artifact)


class Example(BaseModel):
    features: dict[str, FiniteFloat]


@app.get("/health")
def health():
    return {"trained": artifact.exists()}


@app.get("/features")
def schema():
    return bundle()[2]


@app.post("/simulate")
def simulate(example: Example):
    model, cal, names, median = bundle()
    if set(example.features) - set(names):
        raise HTTPException(422, "Unknown feature. See /features")
    x = np.array([[example.features.get(k, v) for k, v in zip(names, median)]])
    values = model.predict(x, pred_contrib=True, num_threads=1)[0]
    p = cal.predict_proba([[values.sum()]])[0, 1]
    top = np.argsort(-abs(values[:-1]))[:8]
    return {
        "score": float(p),
        "median_defaults": len(names) - len(example.features),
        "raw_log_odds_contributions": {names[i]: float(values[i]) for i in top},
    }
