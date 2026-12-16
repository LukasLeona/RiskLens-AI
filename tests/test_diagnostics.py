import numpy as np
import pytest

from src.diagnostics import group_uncertainty, thresholds, wilson


def test_wilson():
    assert wilson(5, 10) == pytest.approx([0.23659, 0.76341], abs=1e-5)
    assert wilson(0, 12)[0] == 0
    assert wilson(12, 12)[1] == 1
    with pytest.raises(ValueError):
        wilson(1, 0)


def test_ties_and_empty_flag_set():
    rows = thresholds([0, 0, 1, 1], [0.1, 0.175, 0.175, 0.8])
    row = rows[35]
    assert row["threshold"] == 0.175 and row["flagged"] == 3
    assert row["detected"] == 2 and row["correct_negatives"] == 1
    assert row["precision"] == 2 / 3 and row["recall"] == 1
    assert rows[-1]["precision"] is None
    assert rows[-1]["recall"] == 0
    assert rows[0]["cost"] == 2


@pytest.mark.parametrize("p", [[-1, 0.2], [0.5, float("nan")], [1.1, 0.9], [0.5]])
def test_invalid_scores(p):
    with pytest.raises(ValueError):
        thresholds([0, 1], p)


def test_intervals_use_class_specific_counts():
    y = np.array([0] * 80 + [1] * 20)
    r = group_uncertainty(y, np.zeros(100), {"g": np.repeat("a", 100)}, 0.175)["g"]["a"]
    assert r["fnr_ci"] == wilson(20, 20)
    assert r["fpr_ci"] == wilson(0, 80)
