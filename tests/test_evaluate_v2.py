"""Verify confidence intervals against direct resampling, including tied scores."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.evaluate_v2 import bootstrap


def test_bootstrap_matches_sklearn():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    a = np.array([0.1, 0.1, 0.2, 0.2, 0.1, 0.4, 0.7, 0.9])
    b = np.array([0.9, 0.1, 0.2, 0.4, 0.3, 0.4, 0.7, 0.7])
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(100):
        j = rng.integers(len(y), size=len(y))
        if len(set(y[j])) == 2:
            differences.append(roc_auc_score(y[j], b[j]) - roc_auc_score(y[j], a[j]))
    low, high = bootstrap(y, [a, b], 100)["difference"]
    assert [low, high] == pytest.approx(np.percentile(differences, [2.5, 97.5]))
    assert bootstrap(y, [a, a], 20)["difference"] == [0, 0]


def test_upgrade_report():
    r = json.loads(Path("reports/upgrade.json").read_text())
    v1 = json.loads(Path("reports/results.json").read_text())
    assert r["cohorts"]["original"]["baseline"] == pytest.approx(v1["test"])
    assert r["features"] == v1["features"] + 102
    assert r["promoted"] == all(v["delta_auc"] > 0 for v in r["cohorts"].values())
    source = json.loads(Path("reports/source.json").read_text())
    assert (
        r["fit_rows"]
        + r["validation_rows"]
        + sum(s["rows"] for s in r["cohorts"].values())
        == source["rows"]["application_train"]
    )
    for row in r["cohorts"].values():
        assert row["delta_auc"] == pytest.approx(
            row["challenger"]["auc"] - row["baseline"]["auc"]
        )
        assert row["challenger_policy"]["threshold"] == r["threshold"]
