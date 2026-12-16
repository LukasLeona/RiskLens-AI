"""Replay the saved model under simulated feed outages without refitting it."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from src.diagnostics import group_uncertainty, thresholds
from src.evaluation import metrics, scenario

RESULTS = Path("reports/results.json")
OUTPUT = Path("reports/diagnostics.json")


def blocks(names):
    """Mask raw and derived signals together, including cross-column summaries."""
    external = {"EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "external_mean"}
    extras = [
        {"debt_share"},
        {"refusal_share"},
        {"late_share", "paid_ratio"},
        set(),
        set(),
    ]
    feeds = [
        "Bureau",
        "Previous applications",
        "Installments",
        "Point of sale",
        "Credit cards",
    ]
    history = {
        label: {k for k in names if k.startswith(f"h{i}_")} | extra
        for i, (label, extra) in enumerate(zip(feeds, extras), 1)
    }
    all_history = set().union(*history.values())
    groups = {"External scores": external, **history, "All history": all_history}
    if any(not cols or not cols.issubset(names) for cols in groups.values()):
        raise ValueError("Incomplete feed mapping")
    return groups


def paired_intervals(y, predictions, draws=300):
    """Resample the same people across conditions, including the baseline."""
    rng = np.random.default_rng(42)
    deltas = {k: [] for k in predictions if k != "Baseline"}
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        ref = roc_auc_score(y[idx], predictions["Baseline"][idx])
        for k, values in deltas.items():
            values.append(roc_auc_score(y[idx], predictions[k][idx]) - ref)
    return {
        k: np.percentile(values, [2.5, 97.5]).tolist() for k, values in deltas.items()
    }


def replay():
    from src.train import cohort

    source = RESULTS.read_text(encoding="utf-8").encode("utf-8")
    report = json.loads(source)
    frame, y, groups, _, _, test, _ = cohort()
    x = frame.iloc[test].to_numpy(copy=True)
    names = list(frame)
    del frame
    y = y[test]
    groups = {k: v[test] for k, v in groups.items()}
    model, cal, trained_names, _ = joblib.load("artifacts/model.joblib")
    if names != trained_names or len(y) != report["sizes"][2]:
        raise ValueError("Training schema or cohort mismatch")

    def predict(data):
        raw = model.predict(data, raw_score=True, num_threads=2)
        return cal.predict_proba(raw[:, None])[:, 1]

    base = predict(x)
    threshold = round(report["policy"]["threshold"], 6)
    baseline = metrics(y, base)
    if any(abs(v - report["test"][k]) > 1e-8 for k, v in baseline.items()):
        raise ValueError("Saved model does not reproduce reported metrics")
    if any(
        v != report["policy"][k]
        for k, v in scenario(y, base, threshold).items()
        if k != "threshold"
    ):
        raise ValueError("Policy counts differ from the published run")

    predictions = {"Baseline": base}
    cases = {}
    feeds = blocks(names)
    if len(feeds["All history"]) != len(names) - report["base"]:
        raise ValueError("Unmapped history feature")
    for label, columns in feeds.items():
        masked = x.copy()
        masked[:, [names.index(k) for k in columns]] = np.nan
        p = predict(masked)
        predictions[label] = p
        cases[label] = {
            "columns": len(columns),
            **metrics(y, p),
            "delta_auc": float(roc_auc_score(y, p) - baseline["auc"]),
            "flag_changes": int(
                np.count_nonzero((p >= threshold) != (base >= threshold))
            ),
            **scenario(y, p, threshold),
        }
        print(label, cases[label]["auc"], flush=True)
    for k, interval in paired_intervals(y, predictions).items():
        cases[k]["delta_auc_ci"] = interval
    output = {
        "results_sha256": hashlib.sha256(source).hexdigest(),
        "cases": cases,
        "grid": thresholds(y, base),
        "groups": group_uncertainty(y, base, groups, threshold),
    }
    staged = OUTPUT.with_suffix(".part")
    staged.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    staged.replace(OUTPUT)


if __name__ == "__main__":
    replay()
