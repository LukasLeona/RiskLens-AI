import numpy as np
import pytest

from src.evaluate_v3 import capacity


def test_fixed_budget_and_ties():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0])
    p = np.array([0.8, 0.8, 0.5, 0.5, 0.1, 0.1, 0.3, 0.2, 0.1, 0.9, 0.1])
    curve = capacity(y, p)
    assert curve["20"]["reviewed"] == 2 and curve["20"]["caught"] == 2
    assert curve["20"]["recall"] == 0.5
    assert curve["100"]["caught"] == 4
    assert curve["100"]["recall"] == 1
    assert curve["100"]["false_flags"] == 7


def test_invalid_capacity_inputs():
    with pytest.raises(ValueError):
        capacity(np.array([0, 1]), np.array([1, np.nan]))
