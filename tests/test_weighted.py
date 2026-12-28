import numpy as np
import pytest
from scipy.special import expit

from src.weighted import WeightedMargins


class Linear:
    def __init__(self, n):
        self.n = n

    def num_feature(self):
        return self.n

    def predict(self, x, *, raw_score, pred_contrib, num_threads):
        return (
            np.column_stack([x, np.ones(len(x))]) if pred_contrib else x.sum(axis=1) + 1
        )


def test_cross_version_attributions():
    w = WeightedMargins(
        [(Linear(1), ["a"]), (Linear(3), ["a", "b", "c"])],
        [0.25, 0.75],
        ["a", "b", "c"],
    )
    x = np.array([[2.0, 3.0, 4.0]])
    shap = w.predict(x, pred_contrib=True)
    np.testing.assert_allclose(shap, [[2.0, 2.25, 3.0, 1.0]])
    np.testing.assert_allclose(shap.sum(axis=1), w.predict(x, raw_score=True))
    np.testing.assert_allclose(expit(shap.sum(axis=1)), w.predict(x))
    with pytest.raises(ValueError, match="width"):
        w.predict(x[:, :1])


@pytest.mark.parametrize("weights", [[0.9], [-1.0, 2.0], [np.nan], [0.7, 0.3]])
def test_reject_invalid_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        WeightedMargins([(Linear(1), ["a"])], weights, ["a"])


def test_reject_misordered_inputs():
    with pytest.raises(ValueError, match="prefix"):
        WeightedMargins([(Linear(1), ["b"])], [1], ["a", "b"])
