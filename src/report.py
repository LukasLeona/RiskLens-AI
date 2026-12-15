"""Render the benchmark and optionally track a completed run locally."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def render(r):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    rows = sorted((v["auc"], k) for k, v in r["validation"].items())
    for i, (auc, k) in enumerate(rows):
        a.barh(k, auc, color="#007f79" if k == "tuned" else "#29425b")
        a.text(auc + 0.002, i, f"{auc:.4f}", va="center")
    a.set_xlim(min(x for x, _ in rows) - 0.015, max(x for x, _ in rows) + 0.025)
    a.set_title("Validation ROC AUC", loc="left", weight="bold")
    a.set_xlabel("Zoomed scale")
    x, y, n = zip(*r["calibration"])
    b.plot([0, max(x)], [0, max(x)], "--", color="#98a9b2")
    b.scatter(x, y, s=[12 + t**0.5 for t in n], color="#007f79")
    b.set(xlabel="Mean predicted probability", ylabel="Observed event rate")
    b.set_title("Holdout calibration", loc="left", weight="bold")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("reports/benchmark.png", dpi=160)


if __name__ == "__main__":
    r = json.loads(Path("reports/results.json").read_text())
    render(r)
    if "--track" in sys.argv:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///artifacts/experiments.db")
        mlflow.set_experiment("RiskLens")
        with mlflow.start_run():
            mlflow.log_params(max(r["trials"], key=lambda row: row["auc"])["params"])
            mlflow.log_metrics({"test_" + k: v for k, v in r["test"].items()})
            for k, vals in r["validation"].items():
                mlflow.log_metrics({k + "_" + m: v for m, v in vals.items()})
            mlflow.log_artifacts("reports")
