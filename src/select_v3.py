"""Freeze a model, calibration and cutoff before loading test predictions."""

import json

import joblib
import lightgbm as lgb
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.boost_v3 import RECIPES
from src.cohort_v3 import LEGACY, ROOT, iter_blocks, load_matrix, read_split
from src.evaluation import metrics, scenario
from src.weighted import WeightedMargins


def compare(y, margins):
    """Try five candidate mixtures, with or without a small incumbent weight."""
    trials = []
    for prior in (0, 0.2):
        for share in (0, 0.25, 0.5, 0.75, 1):
            weights = {
                "history": (1 - prior) * share,
                "compact": (1 - prior) * (1 - share),
                "v2": prior,
            }
            weights = {k: round(w, 4) for k, w in weights.items() if w > 0}
            raw = sum(margins[k] * w for k, w in weights.items())
            trials.append({"weights": weights, **metrics(y, expit(raw))})
    return sorted(trials, key=lambda r: (-r["auc"], len(r["weights"])))


def defaults(train, schema):
    # Column chunks limit peak memory on machines with a small working set.
    medians = []
    for data, cols in iter_blocks(schema):
        for j in range(0, len(cols), 16):
            medians.extend(np.nanmedian(data[train, j : j + 16], axis=0))
    if not np.isfinite(medians).all():
        raise ValueError("A feature has no usable training median")
    return np.array(medians)


def calibrate(y, raw):
    cal = LogisticRegression().fit(raw[:, None], y)
    if cal.coef_[0, 0] <= 0:
        raise ValueError("Calibration would reverse ranking")
    p = cal.predict_proba(raw[:, None])[:, 1]
    policy = min(
        (scenario(y, p, i / 200) for i in range(4, 102)), key=lambda r: r["cost"]
    )
    return cal, policy


def select():
    split = read_split()
    schema = json.loads((ROOT / "columns.json").read_text())
    xv, names = load_matrix(split["validation"], schema)
    y = split["y"][split["validation"]]
    v2, _, original, _ = joblib.load(LEGACY / "model.joblib")
    members = {"v2": (v2, original)}
    curves = {}
    for key in RECIPES:
        model, order, curves[key] = joblib.load(ROOT / f"{key}.joblib")
        if order != names:
            raise ValueError("Refit candidate after feature changes")
        members[key] = (model, order)
    if original != names[: len(original)]:
        raise ValueError("Incumbent order differs from input prefix")
    margins = {
        k: m.predict(xv[:, : len(cols)], raw_score=True, num_threads=2)
        for k, (m, cols) in members.items()
    }
    trials = compare(y, margins)
    best = trials[0]
    print("Selection", best, flush=True)
    weights = best["weights"]
    ensemble = WeightedMargins(
        [members[key] for key in weights], list(weights.values()), names
    )
    raw = sum(w * margins[k] for k, w in weights.items())
    cal, policy = calibrate(y, raw)
    medians = defaults(split["fit"], schema)
    result = {
        "fit": len(split["fit"]),
        "validation": len(y),
        "features": len(names),
        "blocks": {k: len(cols) for k, cols in schema.items()},
        "version": lgb.__version__,
        "models": curves,
        "trials": trials,
        "incumbent_auc": metrics(y, expit(margins["v2"]))["auc"],
        "policy": policy,
    }
    joblib.dump((ensemble, cal, names, medians), ROOT / "candidate.joblib")
    (ROOT / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    select()
