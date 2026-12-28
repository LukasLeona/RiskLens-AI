import numpy as np
from fastapi.testclient import TestClient

import api
from src.evaluation import audit, drift, metrics, scenario

y = np.array([0, 0, 1, 1])
p = np.array([0.1, 0.6, 0.4, 0.8])


def test_boundary():
    assert scenario(y, p, 0.6) == {
        "threshold": 0.6,
        "flagged": 2,
        "false_flags": 1,
        "missed": 1,
        "cost": 6,
    }


def test_rank():
    assert metrics(y, p)["auc"] == 0.75


def test_groups():
    assert not audit(y, p, np.array(["tiny"] * 4), 0.5)
    g = audit(np.tile(y, 30), np.tile(p, 30), np.array(["a"] * 120), 0.5)
    assert g["a"]["fpr"] == g["a"]["fnr"] == 0.5


def test_drift():
    assert drift([0, 3], [0, 3]) == 0
    assert drift([1, 5], [5, 1]) > 0


def test_missing_model(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "artifact", tmp_path / "absent")
    api.bundle.cache_clear()
    client = TestClient(api.app)
    assert not client.get("/health").json()["trained"]
    assert client.post("/simulate", json={"features": {}}).status_code == 503


def test_report():
    import json
    from pathlib import Path

    r = json.loads(Path("reports/results.json").read_text())
    assert sum(x[2] for x in r["calibration"]) == r["sizes"][2]
    assert r["grid"][0]["flagged"] == r["sizes"][2]
    assert all(0 <= r["test"][k] <= 1 for k in ("auc", "ap", "brier"))


def test_simulation():
    import pytest

    if not api.artifact.exists():
        pytest.skip("Requires a locally fitted model")
    client = TestClient(api.app)
    assert client.get("/health").json()["trained"]
    assert client.post("/simulate", json={"features": {"TARGET": 1}}).status_code == 422
    response = client.post("/simulate", json={"features": {"EXT_SOURCE_2": 0.45}})
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["score"] <= 1
    assert len(body["raw_log_odds_contributions"]) == 8


def test_dashboard():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("../dashboard.py", default_timeout=120).run()
    assert not app.exception
    import json
    from pathlib import Path

    latest = json.loads(Path("reports/v3.json").read_text())
    assert app.metric[1].value == format(
        latest["cohorts"]["independent"]["challenger"]["auc"], ".4f"
    )
    app.select_slider[0].set_value(20).run()
    assert not app.exception
    assert app.metric[4].value == format(
        latest["cohorts"]["independent"]["capacity"]["v3"]["20"]["reviewed"], ","
    )
    app.radio[0].set_value("v2 vs v1").run()
    assert not app.exception
    improved = json.loads(Path("reports/upgrade.json").read_text())
    assert app.metric[1].value == format(
        improved["cohorts"]["independent"]["challenger"]["auc"], ".4f"
    )
    app.radio[1].set_value("Original holdout").run()
    assert app.metric[1].value == format(
        improved["cohorts"]["original"]["challenger"]["auc"], ".4f"
    )
    app.radio[0].set_value("Baseline diagnostics").run()
    assert not app.exception
    policy = json.loads(Path("reports/results.json").read_text())["policy"]
    assert app.slider[0].value == round(policy["threshold"] * 100, 1)
    assert app.slider[1].value == 5
    marked = [m.value for m in app.metric if m.label == "Flagged"]
    assert marked == [format(policy["flagged"], ",")]
    app.selectbox[0].select("Bureau").run()
    assert not app.exception
    app.slider[0].set_value(100.0).run()
    assert not app.exception
    assert [m.value for m in app.metric if m.label == "Flagged"] == ["0"]
