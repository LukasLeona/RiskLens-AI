"""Exercise simulation even on CI workers without private model artifacts."""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

import api


@pytest.fixture(scope="module")
def fitted():
    names = ["EXT_SOURCE_2", "late_share", "FLAG_PHONE", "AMT_CREDIT"] + [
        f"test_{i}" for i in range(6)
    ]
    x = np.random.default_rng(42).random((100, len(names)))
    x[:, 2] = x[:, 2].round()
    y = x.mean(axis=1) > 0.5
    model = (
        LGBMClassifier(
            n_estimators=10,
            num_leaves=5,
            min_child_samples=4,
            n_jobs=1,
            random_state=42,
            verbosity=-1,
        )
        .fit(x, y)
        .booster_
    )
    raw = model.predict(x, raw_score=True, num_threads=1)
    cal = LogisticRegression().fit(raw[:, None], y)
    return model, cal, names, np.median(x, axis=0)


@pytest.fixture
def client(fitted, monkeypatch):
    monkeypatch.setattr(api, "bundle", lambda: fitted)
    return TestClient(api.app)


@pytest.mark.parametrize(
    "payload",
    [
        {"features": {"late_share": -0.1}},
        {"features": {"EXT_SOURCE_2": 1.1}},
        {"features": {"FLAG_PHONE": 0.5}},
        {"features": {"AMT_CREDIT": -1}},
        {"features": {"EXT_SOURCE_2": "0.2"}},
        {"features": {"FLAG_PHONE": True}},
        {"features": {"TARGET": 1}},
        {"features": {}, "unexpected": 1},
    ],
)
def test_invalid_overrides(client, payload):
    assert client.post("/simulate", json=payload).status_code == 422


def test_explanation_reconstructs_direct_prediction(client, fitted):
    model, cal, names, median = fitted
    props = client.get("/feature-contract").json()["properties"]
    assert list(props) == client.get("/features").json() == names
    assert props["EXT_SOURCE_2"]["maximum"] == 1
    assert props["AMT_CREDIT"]["default"] == median[3]
    body = client.post(
        "/simulate", json={"features": {"EXT_SOURCE_2": 0, "late_share": 1}}
    ).json()
    assert body["median_defaults"] == len(names) - 2
    x = median.copy()
    x[:2] = [0, 1]
    raw = model.predict(x[None, :], raw_score=True, num_threads=1)[0]
    top = body["raw_log_odds_contributions"]
    assert len(top) == 8
    total = body["baseline_log_odds"] + sum(top.values()) + body["remaining_log_odds"]
    assert total == pytest.approx(raw)
    assert body["raw_log_odds"] == pytest.approx(raw)
    params = body["calibration"]
    logit = params["slope"] * total + params["intercept"]
    assert body["score"] == pytest.approx(1 / (1 + math.exp(-logit)))
    assert body["score"] == pytest.approx(cal.predict_proba([[raw]])[0, 1])
