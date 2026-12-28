import json
from pathlib import Path

import pytest


def test_both_holdouts_and_frozen_weights():
    report = json.loads(Path("reports/v3.json").read_text())
    previous = json.loads(Path("reports/upgrade.json").read_text())
    assert report["fit"] == previous["fit_rows"]
    assert report["validation"] == previous["validation_rows"]
    assert report["features"] == sum(report["blocks"].values()) == 510
    assert len(report["trials"]) == 10
    assert report["trials"][0]["auc"] == max(t["auc"] for t in report["trials"])
    for key, row in report["cohorts"].items():
        prior = previous["cohorts"][key]
        assert row["rows"] == prior["rows"]
        assert row["events"] == prior["events"]
        assert row["baseline"] == pytest.approx(prior["challenger"])
        assert row["policy"]["threshold"] == report["policy"]["threshold"]
        assert row["delta_auc"] == pytest.approx(
            row["challenger"]["auc"] - row["baseline"]["auc"]
        )
        for k, before in row["capacity"]["v2"].items():
            after = row["capacity"]["v3"][k]
            assert (
                before["reviewed"] == after["reviewed"] == row["rows"] * int(k) // 100
            )
            assert after["caught"] + after["false_flags"] == after["reviewed"]
    assert report["promoted"] == all(
        row["delta_auc"] > 0 for row in report["cohorts"].values()
    )
