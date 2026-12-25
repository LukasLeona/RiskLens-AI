"""Equal-weight ensembles of binary LightGBM models."""

import numpy as np
from scipy.special import expit


class MarginEnsemble:
    """Average margins from boosters trained with the same feature order."""

    def __init__(self, boosters):
        self.boosters = tuple(boosters)
        if not self.boosters:
            raise ValueError("Provide at least one booster")
        if any(b.num_feature() != self.num_feature() for b in self.boosters[1:]):
            raise ValueError("Boosters must have equal feature counts")

    def num_feature(self):
        return self.boosters[0].num_feature()

    def predict(self, x, *, raw_score=False, pred_contrib=False, num_threads=1):
        """Average contributions including the baseline, or score the mean margin."""
        shape = (len(x), self.num_feature() + 1) if pred_contrib else (len(x),)
        total = np.zeros(shape, dtype=np.float64)
        for booster in self.boosters:
            values = booster.predict(
                x,
                raw_score=not pred_contrib,
                pred_contrib=pred_contrib,
                num_threads=num_threads,
            )
            if values.shape != shape:
                raise ValueError("Expected binary LightGBM predictions")
            total += values
        total /= len(self.boosters)
        return total if raw_score or pred_contrib else expit(total)
