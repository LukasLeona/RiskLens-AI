import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def metrics(y, p):
    return {
        "auc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def scenario(y, p, t):
    flag = p >= t
    fp = int(np.count_nonzero(flag & (y == 0)))
    fn = int(np.count_nonzero(~flag & (y == 1)))
    return {
        "threshold": float(t),
        "flagged": int(np.count_nonzero(flag)),
        "false_flags": fp,
        "missed": fn,
        "cost": fp + 5 * fn,
    }


def audit(y, p, g, t):
    out = {}
    for k in np.unique(g):
        ix = g == k
        if ix.sum() < 100 or len(np.unique(y[ix])) < 2:
            continue
        r = scenario(y[ix], p[ix], t)
        out[str(k)] = {
            "n": int(ix.sum()),
            "prevalence": float(y[ix].mean()),
            "mean_score": float(p[ix].mean()),
            "fpr": r["false_flags"] / int(sum(y[ix] == 0)),
            "fnr": r["missed"] / int(sum(y[ix] == 1)),
        }
    return out


def drift(reference, current):
    a, b = [
        (np.asarray(x, dtype=float) + 0.5) / (sum(x) + 0.5 * len(x))
        for x in (reference, current)
    ]
    return float(sum((b - a) * np.log(b / a)))


def auc_interval(y, p, draws=300):
    """Percentile interval conditional on the fitted model and cohort."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(42)
    samples = []
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        if np.unique(y[idx]).size == 2:
            samples.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(samples, [2.5, 97.5]).tolist()
