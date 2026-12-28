"""Fit full-schema LightGBM models without touching either audit cohort."""

import argparse
import json

import joblib
import lightgbm as lgb

from src.cohort_v3 import ROOT, load_matrix, read_split
from src.evaluation import metrics

RECIPES = {
    "history": {
        "num_leaves": 31,
        "learning_rate": 0.045,
        "n_estimators": 830,
        "min_child_samples": 110,
        "colsample_bytree": 0.48,
        "subsample": 0.87,
        "subsample_freq": 1,
        "reg_lambda": 8,
        "reg_alpha": 0.3,
        "max_bin": 95,
        "random_state": 42,
    },
    "compact": {
        "num_leaves": 17,
        "learning_rate": 0.055,
        "n_estimators": 900,
        "min_child_samples": 180,
        "colsample_bytree": 0.38,
        "subsample": 0.91,
        "subsample_freq": 1,
        "reg_lambda": 5,
        "reg_alpha": 0.1,
        "max_bin": 127,
        "random_state": 87,
    },
}


def train(label, settings):
    valid = settings["validation"]
    fit = settings["fit"]
    y = settings["y"]
    schema = json.loads((ROOT / "columns.json").read_text())
    print(f"Loading {label}", flush=True)
    x, names = load_matrix(fit, schema)
    xv, _ = load_matrix(valid, schema)
    model = lgb.LGBMClassifier(
        **RECIPES[label], force_col_wise=True, verbosity=-1, n_jobs=2
    )
    trace = {}
    model.fit(
        x,
        y[fit],
        eval_set=[(xv, y[valid])],
        eval_metric="auc",
        callbacks=[
            lgb.record_evaluation(trace),
            lgb.log_evaluation(50),
            lgb.early_stopping(85, first_metric_only=True),
        ],
    )
    booster = model.booster_
    p = booster.predict(xv, num_threads=2)
    stats = {"trees": booster.current_iteration(), **metrics(y[valid], p)}
    series = trace["valid_0"]["auc"]
    stats["curve"] = [
        {"trees": i, "auc": float(s)}
        for i, s in enumerate(series, 1)
        if i % 50 == 0 or i == stats["trees"]
    ]
    print(label, stats, flush=True)
    joblib.dump((booster, names, stats), ROOT / f"{label}.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=list(RECIPES))
    train(parser.parse_args().recipe, read_split())
