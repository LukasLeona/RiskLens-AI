"""Local research demo with validated overrides and additive TreeSHAP explanations."""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, FiniteFloat

from src.applications_v2 import CATEGORIES

INDICATORS = {"app_" + k for values in CATEGORIES.values() for k in values}
app = FastAPI(title="RiskLens research sandbox")
promoted = Path("artifacts/v2/model.joblib")
latest = Path("artifacts/v3/model.joblib")
artifact = next(
    (path for path in (latest, promoted) if path.exists()),
    Path("artifacts/model.joblib"),
)
EXCLUDED = {"SK_ID_CURR", "TARGET", "CODE_GENDER", "DAYS_BIRTH", "age_band"}


@lru_cache
def bundle():
    if not artifact.exists():
        raise HTTPException(503, "Train locally with python -m src.train")
    model, cal, names, medians = joblib.load(artifact)
    if (
        model.num_feature() != len(names)
        or len(set(names)) != len(names)
        or EXCLUDED.intersection(names)
        or tuple(getattr(model, "names", names)) != tuple(names)
        or np.shape(medians) != (len(names),)
        or not np.isfinite(medians).all()
    ):
        raise HTTPException(503, "Model and feature contract are inconsistent")
    return model, cal, names, medians


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    features: dict[str, FiniteFloat]


def constraints(name):
    """Only impose bounds implied by the feature's definition."""
    if (
        name.startswith("FLAG_")
        or name in INDICATORS
        or name
        in {
            "app_employment_missing",
            "app_housing_missing",
            "app_occupation_missing",
            "h2_latest_approved",
            "h2_latest_refused",
            "h2_latest_cash",
            "h2_latest_revolving",
            "h2_latest_cross_sell",
            "h2_latest_office",
            "h2_latest_high_yield",
        }
    ):
        return {"enum": [0, 1]}
    if name == "ext_missing":
        return {"enum": [0, 1, 2, 3]}
    if name == "ext_sum":
        return {"minimum": 0, "maximum": 3}
    if name == "ext_difference_23":
        return {"minimum": -1, "maximum": 1}
    if name.startswith(("bur_", "pos_", "card_", "loan_")):
        if (
            name.endswith("_count")
            or "_days_since_" in name
            or "_months_since_" in name
        ):
            return {"minimum": 0}
        if ("_share" in name and name != "card_atm_draw_share") or "_frequency" in name:
            return {"minimum": 0, "maximum": 1}
    if name.startswith("offer_frequency_"):
        return {"minimum": 0}
    if name.startswith(("h2_", "h3_")) and name.endswith("_share"):
        return {"minimum": 0, "maximum": 1}
    if name.startswith("EXT_SOURCE_") or name in {
        "external_mean",
        "refusal_share",
        "late_share",
        "ext_min",
        "ext_max",
        "ext_range",
        "ext_weighted_123",
        "ext_std",
        "ext_product_12",
        "ext_product_13",
        "ext_product_23",
        "ext_product_123",
    }:
        return {"minimum": 0, "maximum": 1}
    if name in {"AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL", "AMT_GOODS_PRICE"}:
        return {"minimum": 0}
    return {}


@app.get("/health")
def health():
    return {
        "trained": artifact.exists(),
        "version": (
            "v3" if artifact == latest else "v2" if artifact == promoted else "v1"
        )
        if artifact.exists()
        else None,
    }


@app.get("/features")
def schema():
    return bundle()[2]


@app.get("/feature-contract")
def contract():
    """JSON Schema for the features object. Omitted values use training medians."""
    _, _, names, medians = bundle()
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            k: {"type": "number", "default": float(v), **constraints(k)}
            for k, v in zip(names, medians)
        },
    }


@app.post("/simulate")
def simulate(example: Example):
    """Simulate independent overrides. Related ratios stay fixed unless supplied.

    Add the baseline, top contributions and remainder to recover the raw margin.
    The score is sigmoid(slope × margin + intercept). Research use only.
    """
    model, cal, names, median = bundle()
    unknown = sorted(set(example.features) - set(names))
    if unknown:
        raise HTTPException(422, {"unknown": unknown, "see": "/feature-contract"})
    for key, value in example.features.items():
        bounds = constraints(key)
        if (
            ("enum" in bounds and value not in bounds["enum"])
            or ("minimum" in bounds and value < bounds["minimum"])
            or ("maximum" in bounds and value > bounds["maximum"])
        ):
            raise HTTPException(422, {"feature": key, "constraints": bounds})
    x = np.array([[example.features.get(k, v) for k, v in zip(names, median)]])
    values = model.predict(x, pred_contrib=True, num_threads=1)[0]
    margin = float(values.sum())
    p = cal.predict_proba([[margin]])[0, 1]
    rank = np.argsort(-abs(values[:-1]), kind="stable")
    return {
        "score": float(p),
        "median_defaults": len(names) - len(example.features),
        "raw_log_odds_contributions": {names[i]: float(values[i]) for i in rank[:8]},
        "baseline_log_odds": float(values[-1]),
        "remaining_log_odds": float(values[rank[8:]].sum()),
        "raw_log_odds": margin,
        "calibration": {
            "slope": float(cal.coef_[0, 0]),
            "intercept": float(cal.intercept_[0]),
        },
    }
