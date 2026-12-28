"""A convex blend can include a frozen model using a prefix of the new schema."""

import numpy as np
from scipy.special import expit


class WeightedMargins:
    def __init__(self, members, weights, names):
        self.names = tuple(names)
        self.members = tuple(members)
        self.weights = np.asarray(weights, dtype=float)
        if (
            self.weights.shape != (len(self.members),)
            or np.any(self.weights <= 0)
            or not np.isclose(self.weights.sum(), 1, rtol=0, atol=1e-9)
        ):
            raise ValueError("Expected positive weights summing to one")
        for model, order in self.members:
            if (
                model.num_feature() != len(order)
                or tuple(order) != self.names[: len(order)]
            ):
                raise ValueError("Member schema must be a prefix of the input schema")

    def num_feature(self):
        return len(self.names)

    def predict(self, x, *, raw_score=False, pred_contrib=False, num_threads=1):
        if x.ndim != 2 or x.shape[1] != self.num_feature():
            raise ValueError("Wrong input width")
        size = (len(x), self.num_feature() + 1) if pred_contrib else (len(x),)
        total = np.zeros(size, dtype=float)
        for (model, order), weight in zip(self.members, self.weights):
            values = model.predict(
                x[:, : len(order)],
                raw_score=not pred_contrib,
                pred_contrib=pred_contrib,
                num_threads=num_threads,
            )
            if pred_contrib:
                # The last column is always the intercept, regardless of model width.
                total[:, : len(order)] += weight * values[:, :-1]
                total[:, -1] += weight * values[:, -1]
            else:
                total += weight * values
        return total if raw_score or pred_contrib else expit(total)
