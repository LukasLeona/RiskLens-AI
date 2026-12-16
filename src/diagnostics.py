"""Post-fit diagnostics. Never fit or select a threshold on these rows."""

from math import sqrt

import numpy as np

from src.evaluation import scenario


def wilson(successes, n):
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("Expected 0 <= successes <= n and n > 0")
    z = 1.959963984540054
    phat = successes / n
    den = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / den
    half = z * sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / den
    return [
        0.0 if successes == 0 else center - half,
        1.0 if successes == n else center + half,
    ]


def thresholds(y, p):
    """Half-point grid. Include ties in the flagged set at every cutoff."""
    y, p = np.asarray(y), np.asarray(p)
    if y.shape != p.shape or y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError(
            "Expected a binary cohort with both labels and matching scores"
        )
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Expected finite probabilities in [0, 1]")
    events = int(y.sum())
    rows = []
    for i in range(201):
        row = scenario(y, p, i / 200)
        tp = events - row["missed"]
        row.update(
            detected=tp,
            correct_negatives=len(y) - events - row["false_flags"],
            precision=tp / row["flagged"] if row["flagged"] else None,
            recall=tp / events,
        )
        rows.append(row)
    return rows


def group_uncertainty(y, p, groups, threshold):
    result = {}
    for field, values in groups.items():
        result[field] = {}
        for label in np.unique(values):
            ix = values == label
            n = int(ix.sum())
            positives = int(y[ix].sum())
            negatives = n - positives
            if n < 100 or min(positives, negatives) == 0:
                continue
            row = scenario(y[ix], p[ix], threshold)
            result[field][str(label)] = {
                "events": positives,
                "non_events": negatives,
                "fnr_ci": wilson(row["missed"], positives),
                "fpr_ci": wilson(row["false_flags"], negatives),
            }
    return result
