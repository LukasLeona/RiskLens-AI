"""Verify margin averaging against independent LightGBM predictions."""

import joblib
import numpy as np
import pytest
from lightgbm import LGBMClassifier

from src.ensemble import MarginEnsemble


@pytest.fixture(scope="module")
def fitted():
    x = np.random.default_rng(42).normal(size=(96, 4))
    boosters = [
        LGBMClassifier(
            n_estimators=8, num_leaves=4, n_jobs=1, random_state=42, verbosity=-1
        )
        .fit(x, x[:, i] > i / 2)
        .booster_
        for i in range(2)
    ]
    return boosters, x[:10]


@pytest.mark.parametrize("count", [1, 2])
def test_round_trip_and_additivity(tmp_path, fitted, count):
    boosters, x = fitted
    boosters = boosters[:count]
    path = tmp_path / "ensemble.joblib"
    joblib.dump(MarginEnsemble(boosters), path)
    restored = joblib.load(path)
    assert restored.num_feature() == x.shape[1]
    margins = np.mean(
        [b.predict(x, raw_score=True, num_threads=1) for b in boosters], axis=0
    )
    contributions = np.mean(
        [b.predict(x, pred_contrib=True, num_threads=1) for b in boosters], axis=0
    )
    np.testing.assert_allclose(restored.predict(x, raw_score=True), margins)
    np.testing.assert_allclose(restored.predict(x), 1 / (1 + np.exp(-margins)))
    shap = restored.predict(x, pred_contrib=True)
    np.testing.assert_allclose(shap, contributions)
    np.testing.assert_allclose(shap.sum(axis=1), margins, atol=1e-12)


def test_reject_invalid_ensemble(fitted):
    boosters, _ = fitted
    with pytest.raises(ValueError, match="at least one"):
        MarginEnsemble([])
    with pytest.raises(ValueError, match="feature counts"):
        MarginEnsemble(
            [
                boosters[0],
                LGBMClassifier(n_estimators=1, n_jobs=1, verbosity=-1)
                .fit([[0], [1]], [0, 1])
                .booster_,
            ]
        )
