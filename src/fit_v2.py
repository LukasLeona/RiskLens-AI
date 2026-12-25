"""Train challengers on a common fit split. Only validation drives selection."""

import argparse
import functools
import gc
import json
import operator
from itertools import combinations

import joblib
import lightgbm as lgb
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.cohort_v2 import ROOT
from src.ensemble import MarginEnsemble
from src.evaluation import metrics, scenario

RECIPES = {
    "control": {
        "num_leaves": 27,
        "learning_rate": 0.03449530539372872,
        "n_estimators": 167,
        "min_child_samples": 72,
    },
    "expanded": {
        "num_leaves": 27,
        "learning_rate": 0.03449530539372872,
        "n_estimators": 167,
        "min_child_samples": 72,
    },
    "regularized": {
        "num_leaves": 31,
        "learning_rate": 0.045,
        "n_estimators": 550,
        "min_child_samples": 110,
        "colsample_bytree": 0.48,
        "subsample": 0.87,
        "subsample_freq": 1,
        "reg_lambda": 8,
        "reg_alpha": 0.3,
        "max_bin": 95,
    },
    "shallow": {
        "num_leaves": 15,
        "learning_rate": 0.053,
        "n_estimators": 620,
        "min_child_samples": 160,
        "colsample_bytree": 0.68,
        "subsample": 0.92,
        "subsample_freq": 1,
        "reg_lambda": 4,
        "max_bin": 127,
    },
}


def matrix(rows, base_only=False):
    spec = json.loads((ROOT / "columns.json").read_text())
    if base_only:
        spec = {"features": spec["features"]}
    names = functools.reduce(operator.iadd, spec.values(), [])
    x = np.empty((len(rows), len(names)), dtype=np.float32)
    start = 0
    for file, cols in spec.items():
        block = np.load(ROOT / (file + ".npy"), mmap_mode="r")
        for i in range(0, len(rows), 8192):
            x[i : i + 8192, start : start + len(cols)] = block[rows[i : i + 8192]]
        start += len(cols)
    return x, names


def fit(label):
    with np.load(ROOT / "split.npz") as data:
        y, train, val = data["y"], data["fit"], data["validation"]
    control = label == "control"
    print("Loading", label, flush=True)
    x, names = matrix(train, control)
    xv, _ = matrix(val, control)
    opts = RECIPES[label]
    clf = lgb.LGBMClassifier(
        random_state=42, n_jobs=2, verbosity=-1, force_col_wise=True, **opts
    )
    callbacks = [lgb.log_evaluation(50)]
    if label in {"regularized", "shallow"}:
        callbacks.append(lgb.early_stopping(60, first_metric_only=True))
    clf.fit(
        x, y[train], eval_set=[(xv, y[val])], eval_metric="auc", callbacks=callbacks
    )
    booster = clf.booster_
    raw = booster.predict(xv, raw_score=True, num_threads=2)
    print(label, booster.current_iteration(), metrics(y[val], expit(raw)), flush=True)
    joblib.dump((booster, names), ROOT / (label + ".joblib"))
    del x, xv, clf
    gc.collect()


def select():
    """Choose by validation AUC alone. Freeze before opening either test set."""
    with np.load(ROOT / "split.npz") as data:
        val, train = data["validation"], data["fit"]
        y = data["y"][val]
    xv, names = matrix(val)
    models = {}
    margins = {}
    experiments = {}
    for label in RECIPES:
        booster, cols = joblib.load(ROOT / (label + ".joblib"))
        if cols != names[: len(cols)] or (label != "control" and names != cols):
            raise ValueError("Training feature order changed")
        raw = booster.predict(xv[:, : len(cols)], raw_score=True, num_threads=2)
        experiments[label] = {
            **metrics(y, expit(raw)),
            "trees": booster.current_iteration(),
        }
        if label != "control":
            models[label] = booster
            margins[label] = raw

    # Include all equally weighted subsets of the three full-schema models.
    for size in range(2, len(models) + 1):
        for combo in combinations(models, size):
            label = "+".join(combo)
            margins[label] = np.mean([margins[k] for k in combo], axis=0)
            experiments[label] = metrics(y, expit(margins[label]))
    winner = max(margins, key=lambda k: experiments[k]["auc"])
    cal = LogisticRegression().fit(margins[winner][:, None], y)
    if cal.coef_[0, 0] <= 0:
        raise ValueError("Calibration would reverse ranking")
    p = cal.predict_proba(margins[winner][:, None])[:, 1]
    threshold = min(
        (scenario(y, p, i / 200) for i in range(4, 102)), key=lambda row: row["cost"]
    )["threshold"]
    ensemble = MarginEnsemble([models[k] for k in winner.split("+")])
    x, _ = matrix(train)
    medians = np.nanmedian(x, axis=0)
    if not np.isfinite(medians).all():
        raise ValueError("Unusable median for simulation")
    description = {
        "selected": winner,
        "validation": experiments,
        "threshold": threshold,
        "features": len(names),
        "lightgbm": lgb.__version__,
        "fit_rows": len(train),
        "validation_rows": len(val),
    }
    joblib.dump((ensemble, cal, names, medians), ROOT / "candidate.joblib")
    (ROOT / "selection.json").write_text(
        json.dumps(description, indent=2, allow_nan=False)
    )
    print(json.dumps(description, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=[*RECIPES, "select"])
    recipe = parser.parse_args().recipe
    if recipe == "select":
        select()
    else:
        fit(recipe)
