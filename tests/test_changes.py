from collections import defaultdict

import numpy as np

from src.changes import changes, ratio


def test_divide():
    np.testing.assert_allclose(
        ratio(np.array([0, 1, 2, 3]), np.array([1, 0, np.nan, 3])),
        [0, np.nan, np.nan, 1],
    )


def test_absent_debt_is_not_zero():
    x = defaultdict(lambda: np.full(2, np.nan))
    x.update(
        AMT_INCOME_TOTAL=np.array([200, 200]),
        AMT_CREDIT=np.array([80, 80]),
        bur_active_debt=np.array([0, np.nan]),
    )
    new = changes(x)
    np.testing.assert_allclose(new["change_total_income"], [0.4, np.nan])
    assert np.isnan(new["change_requested_vs_debt"]).all()
    assert "TARGET" not in x
