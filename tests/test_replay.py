"""Check the published aggregates without requiring applicant records or weights."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.replay import paired_intervals

raw = Path("reports/results.json").read_text(encoding="utf-8")
report = json.loads(raw)
extra = json.loads(Path("reports/diagnostics.json").read_text())


def test_snapshot_matches_base_and_frozen_policy():
    assert hashlib.sha256(raw.encode()).hexdigest() == extra["results_sha256"]
    row = extra["grid"][round(report["policy"]["threshold"] * 200)]
    for field, value in report["policy"].items():
        assert row[field] == pytest.approx(value)
    for row in extra["grid"]:
        assert row["flagged"] == row["detected"] + row["false_flags"]
        assert (
            row["flagged"] + row["missed"] + row["correct_negatives"]
            == report["sizes"][2]
        )
        assert row["cost"] == row["false_flags"] + 5 * row["missed"]
    for row in report["grid"]:
        check = extra["grid"][round(row["threshold"] * 200)]
        for k, v in row.items():
            assert check[k] == pytest.approx(v)


def test_group_denominators():
    for field, groups in report["groups"].items():
        for name, stats in groups.items():
            cols = extra["groups"][field][name]
            assert cols["events"] + cols["non_events"] == stats["n"]
            for k in ("fnr", "fpr"):
                low, high = cols[k + "_ci"]
                assert 0 <= low <= stats[k] <= high <= 1


def test_paired_resampling_zero_for_identical_predictions():
    p = np.linspace(0.01, 0.99, 40)
    result = paired_intervals(
        np.arange(40) % 2, {"Baseline": p, "Same": p.copy()}, draws=10
    )
    assert result["Same"] == [0, 0]


def test_outage_coverage():
    cases = extra["cases"]
    assert len(cases) == 7
    assert cases["External scores"]["columns"] == 4
    assert cases["All history"]["columns"] == report["features"] - report["base"]
    for case in cases.values():
        assert case["auc"] - report["test"]["auc"] == pytest.approx(case["delta_auc"])
        assert case["threshold"] == pytest.approx(report["policy"]["threshold"])
        assert 0 <= case["flag_changes"] <= report["sizes"][2]
