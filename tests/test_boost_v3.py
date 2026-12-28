import json

import joblib
import numpy as np

from src import boost_v3, cohort_v3


def test_boost_uses_only_development_partitions(tmp_path, monkeypatch):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(700, 6))
    y = (x[:, 0] + rng.normal(size=700) > 0.25).astype(int)
    np.save(tmp_path / "derived_sample.npy", x)
    (tmp_path / "columns.json").write_text(
        json.dumps({"derived_sample": list("abcdef")})
    )
    monkeypatch.setattr(boost_v3, "ROOT", tmp_path)
    monkeypatch.setattr(cohort_v3, "ROOT", tmp_path)
    monkeypatch.setitem(
        boost_v3.RECIPES,
        "toy",
        {"n_estimators": 20, "num_leaves": 6, "random_state": 42},
    )
    boost_v3.train(
        "toy", {"y": y, "fit": np.arange(500), "validation": np.arange(500, 700)}
    )
    model, names, stats = joblib.load(tmp_path / "toy.joblib")
    assert model.num_feature() == len(names) == 6
    assert 0.5 < stats["auc"] <= 1.0
    assert any(p["trees"] == stats["trees"] for p in stats["curve"])
