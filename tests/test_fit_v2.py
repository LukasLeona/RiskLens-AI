"""Fast tests of validation-only fitting and frozen candidate selection."""

import json

import joblib
import numpy as np

from src import fit_v2


def test_selection_without_holdout_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(fit_v2, "ROOT", tmp_path)
    rng = np.random.default_rng(42)
    x = rng.random((600, 6), dtype=np.float32)
    y = (x[:, 0] + 0.5 * x[:, 2] + rng.normal(0, 0.18, 600) > 0.85).astype(int)
    np.savez(
        tmp_path / "split.npz", y=y, fit=np.arange(400), validation=np.arange(400, 600)
    )
    np.save(tmp_path / "features.npy", x[:, :2])
    np.save(tmp_path / "extra.npy", x[:, 2:])
    (tmp_path / "columns.json").write_text(
        json.dumps({"features": ["a", "b"], "extra": ["c", "d", "e", "f"]})
    )
    for label in fit_v2.RECIPES:
        monkeypatch.setitem(
            fit_v2.RECIPES, label, {"n_estimators": 10, "num_leaves": 5}
        )
        fit_v2.fit(label)
    fit_v2.select()
    r = json.loads((tmp_path / "selection.json").read_text())
    m, cal, names, median = joblib.load(tmp_path / "candidate.joblib")
    assert names == list("abcdef")
    assert len(r["validation"]) == 8
    assert len(m.boosters) == len(r["selected"].split("+"))
    assert r["validation"][r["selected"]]["auc"] == max(
        v["auc"] for k, v in r["validation"].items() if k != "control"
    )
    assert cal.coef_[0, 0] > 0
    np.testing.assert_allclose(median, np.median(x[:400], axis=0))
