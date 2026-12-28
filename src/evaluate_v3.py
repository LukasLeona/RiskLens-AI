"""Compare locked v3 against v2 on the same rows and at equal review capacity."""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np

from src.cohort_v3 import LEGACY, ROOT, load_matrix, read_split
from src.evaluate_v2 import bootstrap, score
from src.evaluation import audit, metrics, scenario

REPORT = Path("reports/v3.json")


def capacity(y, p):
    """Review the highest scores first, breaking ties in the saved row order."""
    if len(y) != len(p) or not np.isfinite(p).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected a binary cohort with aligned finite scores")
    found = y[np.argsort(-p, kind="stable")].cumsum()
    out = {}
    for share in [1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100]:
        n = max(1, len(y) * share // 100)
        tp = int(found[n - 1])
        out[str(share)] = {
            "reviewed": n,
            "caught": tp,
            "precision": tp / n,
            "recall": tp / int(found[-1]),
            "false_flags": n - tp,
        }
    return out


def importances(bundle, x, names):
    """Use a seeded sample to keep tree explanations inexpensive."""
    subset = np.random.default_rng(2026).choice(
        len(x), size=min(len(x), 512), replace=False
    )
    model = bundle[0]
    c = model.predict(x[subset], pred_contrib=True, num_threads=2)
    raw = model.predict(x[subset], raw_score=True, num_threads=2)
    if not np.allclose(c.sum(axis=1), raw, atol=1e-6):
        raise ValueError("Additive contributions disagree with model")
    mag = np.abs(c[:, :-1]).mean(axis=0)
    return {names[i]: float(mag[i]) for i in np.argsort(-mag)[:30]}


def evaluate():
    schema = json.loads((ROOT / "columns.json").read_text())
    summary = json.loads((ROOT / "selection.json").read_text())
    report = json.loads(Path("reports/upgrade.json").read_text())
    data = read_split()
    old = joblib.load(LEGACY / "model.joblib")
    new = joblib.load(ROOT / "candidate.joblib")
    cutoff = summary["policy"]["threshold"]
    summary["cohorts"] = {}
    for key in ["original", "independent"]:
        idx = data[key]
        x, names = load_matrix(idx, schema)
        y = data["y"][idx]
        a, b = score(old, x, names), score(new, x, names)
        before, after = metrics(y, a), metrics(y, b)
        original = report["cohorts"][key]
        if len(y) != original["rows"] or any(
            abs(before[k] - v) > 1e-8 for k, v in original["challenger"].items()
        ):
            raise ValueError("Replayed v2 score differs from baseline report")
        print(key, before, after, flush=True)
        summary["cohorts"][key] = {
            "rows": len(y),
            "events": int(y.sum()),
            "baseline": before,
            "challenger": after,
            "delta_auc": after["auc"] - before["auc"],
            "auc_intervals": bootstrap(y, [a, b], 1000),
            "replay_policy": scenario(y, a, report["threshold"]),
            "policy": scenario(y, b, cutoff),
            "capacity": {"v2": capacity(y, a), "v3": capacity(y, b)},
            "groups": {g: audit(y, b, data[g][idx], cutoff) for g in ("age", "gender")},
        }
        if key == "independent":
            summary["shap"] = importances(new, x, names)
    summary["promoted"] = all(
        row["delta_auc"] > 0 for row in summary["cohorts"].values()
    )
    if summary["promoted"]:
        staged = ROOT / "promoted.part"
        shutil.copyfile(ROOT / "candidate.joblib", staged)
        staged.replace(ROOT / "model.joblib")
    elif (ROOT / "model.joblib").exists():
        raise RuntimeError(
            "Previous v3 promotion found. Archive the local bundle before retrying."
        )
    stage = REPORT.with_suffix(".part")
    stage.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    stage.replace(REPORT)


if __name__ == "__main__":
    evaluate()
