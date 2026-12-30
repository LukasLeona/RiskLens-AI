"""Reproduce the comparison in separate processes to release memory after every fit."""

import argparse
import subprocess
import sys
from pathlib import Path


def plan(archive, from_scratch=False):
    if from_scratch:
        yield ("features", archive)
        yield ("train",)
        yield ("replay",)
        yield ("report",)
        for module in ("applications_v2", "history_v2"):
            yield (module, archive)
        yield ("cohort_v2",)
        for recipe in ("control", "expanded", "regularized", "shallow", "select"):
            yield ("fit_v2", recipe)
        yield ("evaluate_v2",)
    for module in ("bureau_v3", "cards_v3", "contracts_v3"):
        yield (module, archive)
    yield ("cohort_v3",)
    yield ("offers",)
    yield ("boost_v3", "history")
    yield ("boost_v3", "compact")
    yield ("select_v3",)
    yield ("evaluate_v3",)


def missing_inputs():
    required = [
        "artifacts/features.parquet",
        "artifacts/v2/model.joblib",
        "artifacts/v2/split.npz",
        "artifacts/v2/columns.json",
        "artifacts/v2/features.npy",
        "artifacts/v2/applications_v2.npy",
        "artifacts/v2/history_v2.npy",
        "reports/upgrade.json",
    ]
    return [name for name in required if not Path(name).is_file()]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", nargs="?", default="home.zip")
    cli.add_argument(
        "--from-scratch",
        action="store_true",
        help="Also train v1 and v2 in a clean checkout",
    )
    cli.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the ordered stages without downloading data or fitting models",
    )
    args = cli.parse_args()
    if args.dry_run:
        for stage in plan(args.archive, args.from_scratch):
            print("src." + stage[0], *stage[1:])
        return
    if not args.from_scratch and (missing := missing_inputs()):
        cli.error(
            "Missing v2 inputs: "
            + ", ".join(missing)
            + ". Add --from-scratch to train all three versions."
        )
    for module, *values in plan(args.archive, args.from_scratch):
        print("Running", module, *values, flush=True)
        subprocess.run([sys.executable, "-m", "src." + module, *values], check=True)


if __name__ == "__main__":
    main()
