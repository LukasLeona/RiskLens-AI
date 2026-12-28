import numpy as np
import pytest

from src.select_v3 import calibrate, compare


def test_candidate_grid():
    y = np.array([0, 1, 0, 1])
    trials = compare(y, {"history": 2 * y - 1, "compact": 1 - 2 * y, "v2": np.zeros(4)})
    assert len(trials) == 10
    assert trials[0]["weights"] == {"history": 1}
    assert all(sum(t["weights"].values()) == pytest.approx(1) for t in trials)
    assert trials[0]["auc"] == 1 and trials[-1]["auc"] == 0


def test_calibration_only_preserves_rank():
    y = np.array([0, 1] * 10)
    with pytest.raises(ValueError, match="reverse"):
        calibrate(y, 1 - y)
    model, row = calibrate(y, y)
    assert model.coef_[0, 0] > 0 and row["cost"] == 0
