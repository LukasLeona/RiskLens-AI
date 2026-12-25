"""Evaluate the locked challenger and incumbent on identical rows."""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np

from src.cohort_v2 import ROOT
from src.evaluation import audit, metrics, scenario
from src.fit_v2 import matrix

REPORT = Path("reports/upgrade.json")


def bootstrap(y, pairs, draws=1000):
    """Paired percentile intervals. Sort scores once and give ties half credit."""
    rng = np.random.default_rng(42)
    ranks = [np.unique(p, return_inverse=True)[1] for p in pairs]
    samples = []
    for _ in range(draws):
        idx = rng.integers(len(y), size=len(y))
        pos = idx[y[idx] == 1]
        neg = idx[y[idx] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        values = []
        for rank in ranks:
            negatives = np.bincount(rank[neg], minlength=len(y))
            r = rank[pos]
            wins = negatives.cumsum()[r] - 0.5 * negatives[r]
            values.append(wins.mean() / len(neg))
        samples.append([*values, values[1] - values[0]])
    if not samples:
        raise ValueError("Bootstrap needs both outcomes")
    limits = np.percentile(samples, [2.5, 97.5], axis=0)
    return dict(zip(["baseline", "challenger", "difference"], limits.T.tolist()))


def score(bundle, x, names):
    model, cal, order, _ = bundle
    if names[: len(order)] != order or model.num_feature() != len(order):
        raise ValueError("Model schema does not match evaluation data")
    raw = model.predict(x[:, : len(order)], raw_score=True, num_threads=2)
    return cal.predict_proba(raw[:, None])[:, 1]


def evaluate():
    summary = json.loads((ROOT / "selection.json").read_text())
    previous = json.loads(Path("reports/results.json").read_text())
    reference = joblib.load("artifacts/model.joblib")
    challenger = joblib.load(ROOT / "candidate.joblib")
    summary["baseline_validation"] = previous["validation"]["tuned"]
    summary["baseline_features"] = len(reference[2])
    summary["bootstrap_draws"] = 1000
    summary["cohorts"] = {}
    with np.load(ROOT / "split.npz") as data:
        for key in ("original", "independent"):
            rows = data[key]
            x, names = matrix(rows)
            y = data["y"][rows]
            p0 = score(reference, x, names)
            p1 = score(challenger, x, names)
            m0, m1 = metrics(y, p0), metrics(y, p1)
            if key == "original" and any(
                abs(m0[k] - v) > 1e-8 for k, v in previous["test"].items()
            ):
                raise ValueError(
                    "Original holdout mismatch. Rebuild the baseline and its report."
                )
            print(key, m0, m1, flush=True)
            summary["cohorts"][key] = {
                "rows": len(y),
                "events": int(y.sum()),
                "baseline": m0,
                "challenger": m1,
                "delta_auc": m1["auc"] - m0["auc"],
                "auc_intervals": bootstrap(y, [p0, p1]),
                "baseline_policy": scenario(y, p0, previous["policy"]["threshold"]),
                "challenger_policy": scenario(y, p1, summary["threshold"]),
                "groups": {
                    k: audit(y, p1, data[k][rows], summary["threshold"])
                    for k in ["gender", "age"]
                },
            }
    summary["promoted"] = all(c["delta_auc"] > 0 for c in summary["cohorts"].values())
    if summary["promoted"]:
        staged = ROOT / "promoted.part"
        shutil.copyfile(ROOT / "candidate.joblib", staged)
        staged.replace(ROOT / "model.joblib")
    elif (ROOT / "model.joblib").exists():
        raise RuntimeError(
            "Previous promotion exists. Use a clean artifact directory before a new comparison."
        )
    REPORT.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    evaluate()
