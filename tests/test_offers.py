from collections import defaultdict

import numpy as np

from src.offers import offer_context


def test_unseen_terms_do_not_influence_reference():
    x = defaultdict(lambda: np.ones(52, dtype=np.float32))
    x["AMT_ANNUITY"] = np.array([10.0] * 50 + [20.0, 20.0])
    fit = np.arange(50)
    result = offer_context(x, fit)
    assert result["offer_frequency_due"][-1] == 0
    assert result["offer_relative_due_by_price_bin"][-1] == 2
    x["AMT_ANNUITY"][-1] = 2000
    again = offer_context(x, fit)
    for k in result:
        np.testing.assert_allclose(result[k][fit], again[k][fit])
    assert "TARGET" not in x


def test_median_requires_thirty_observed_values_per_measure():
    x = defaultdict(lambda: np.ones(31, dtype=np.float32))
    x["AMT_ANNUITY"] = np.array([10.0] * 29 + [np.nan, 20.0])
    fit = np.arange(30)
    result = offer_context(x, fit)
    assert np.isnan(result["offer_relative_due_by_price_bin"][-1])
    assert result["offer_relative_income_by_price_bin"][-1] == 1
    x["AMT_ANNUITY"][29] = 10.0
    assert offer_context(x, fit)["offer_relative_due_by_price_bin"][-1] == 2
