"""Summarize card and POS contract snapshots before the application month."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import duckdb

from src.data import KEY, fetch

# Each row is one contract snapshot. The six-month contrasts require observations
# in both windows. Exclude the ambiguous application month along with future data.
CARDS = """
WITH snapshots AS (
    SELECT SK_ID_CURR, MONTHS_BALANCE m,
        m >= -6 recent, m BETWEEN -12 AND -7 prior_window,
        (NAME_CONTRACT_STATUS = 'Active')::int active_flag,
        AMT_BALANCE / nullif(AMT_CREDIT_LIMIT_ACTUAL, 0) utilization,
        AMT_DRAWINGS_ATM_CURRENT atm, AMT_DRAWINGS_CURRENT drawn,
        AMT_PAYMENT_TOTAL_CURRENT paid, AMT_INST_MIN_REGULARITY minimum_due,
        SK_DPD dpd, SK_DPD_DEF dpd_def
    FROM raw WHERE MONTHS_BALANCE < 0 AND SK_ID_CURR IS NOT NULL
)
SELECT SK_ID_CURR,
    -max(m) AS card_months_since_seen,
    -max(m) FILTER (dpd > 0) AS card_months_since_late,
    -max(m) FILTER (drawn > 0) AS card_months_since_draw,
    count(*) FILTER (recent) AS card_snapshots_6m,
    avg(active_flag) FILTER (recent) AS card_active_share_6m,
    avg(utilization) AS card_utilization_mean,
    max(utilization) AS card_utilization_max,
    stddev_pop(utilization) AS card_utilization_std,
    avg(utilization) FILTER (recent) AS card_utilization_6m,
    avg(utilization) FILTER (recent) - avg(utilization) FILTER (prior_window)
        AS card_utilization_delta,
    avg((utilization >= 0.8)::int) FILTER (recent) AS card_high_use_share_6m,
    avg((utilization > 1)::int) AS card_over_limit_share,
    avg((atm > 0)::int) AS card_atm_frequency,
    avg((atm > 0)::int) FILTER (recent) AS card_atm_frequency_6m,
    avg(atm) FILTER (atm > 0) AS card_atm_amount_when_used,
    sum(atm) FILTER (drawn > 0) /
        nullif(sum(drawn) FILTER (atm IS NOT NULL AND drawn > 0), 0) AS card_atm_draw_share,
    avg((paid < minimum_due)::int) FILTER (minimum_due > 0) AS card_under_min_share,
    avg((paid < minimum_due)::int) FILTER (minimum_due > 0 AND recent)
        AS card_under_min_share_6m,
    avg(paid / minimum_due) FILTER (minimum_due > 0) AS card_payment_to_minimum,
    avg((dpd > 0)::int) AS card_late_share,
    avg((dpd > 0)::int) FILTER (recent) AS card_late_share_6m,
    max(dpd) FILTER (recent) AS card_max_dpd_6m,
    max(dpd_def) FILTER (recent) AS card_max_dpd_def_6m,
    avg((dpd >= 30)::int) FILTER (m >= -12) AS card_30d_late_share_12m
FROM snapshots GROUP BY SK_ID_CURR
"""

POS = """
WITH snapshots AS (
    SELECT SK_ID_CURR, MONTHS_BALANCE m,
        m >= -6 recent, m BETWEEN -12 AND -7 prior_window,
        (NAME_CONTRACT_STATUS = 'Active')::int active_flag,
        (NAME_CONTRACT_STATUS = 'Completed')::int completed,
        CNT_INSTALMENT_FUTURE remaining,
        remaining / nullif(CNT_INSTALMENT, 0) remaining_fraction,
        SK_DPD dpd, SK_DPD_DEF dpd_def
    FROM raw WHERE MONTHS_BALANCE < 0 AND SK_ID_CURR IS NOT NULL
)
SELECT SK_ID_CURR,
    -max(m) AS pos_months_since_seen,
    -max(m) FILTER (completed = 1) AS pos_months_since_completed,
    -max(m) FILTER (dpd > 0) AS pos_months_since_late,
    -max(m) FILTER (dpd_def > 0) AS pos_months_since_late_def,
    count(*) FILTER (recent) AS pos_snapshots_6m,
    count(*) FILTER (recent AND active_flag = 1) AS pos_active_snapshots_6m,
    avg(completed) AS pos_completed_share,
    avg(active_flag) FILTER (recent) AS pos_active_share_6m,
    avg(remaining) FILTER (recent) AS pos_remaining_6m,
    max(remaining) FILTER (recent) AS pos_max_remaining_6m,
    avg(remaining) FILTER (recent) - avg(remaining) FILTER (prior_window)
        AS pos_remaining_delta,
    avg(remaining_fraction) FILTER (recent) AS pos_remaining_fraction_6m,
    avg(remaining_fraction) FILTER (recent) - avg(remaining_fraction) FILTER (prior_window)
        AS pos_remaining_fraction_delta,
    avg((dpd > 0)::int) AS pos_late_share,
    avg((dpd > 0)::int) FILTER (recent) AS pos_late_share_6m,
    avg((dpd_def > 0)::int) FILTER (recent) AS pos_late_def_share_6m,
    avg((dpd >= 30)::int) FILTER (m >= -12) AS pos_30d_late_share_12m,
    max(dpd) FILTER (recent) AS pos_max_dpd_6m,
    max(dpd_def) FILTER (recent) AS pos_max_dpd_def_6m,
    avg(dpd) FILTER (recent) AS pos_mean_dpd_6m
FROM snapshots GROUP BY SK_ID_CURR
"""


def build(
    path: Path = Path("home.zip"), output: Path = Path("artifacts/cards_v3.parquet")
):
    fetch(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder, ZipFile(path) as archive:
        stage = Path(folder)
        csv = stage / "snapshots.csv"
        result = stage / output.name
        with duckdb.connect(str(stage / "history.db")) as db:
            db.execute(
                "SET threads=1; SET memory_limit='320MB'; SET preserve_insertion_order=false"
            )
            for source, table, query in [
                ("credit_card_balance.csv", "cards", CARDS),
                ("POS_CASH_balance.csv", "pos", POS),
            ]:
                print(f"Summarizing {source}", flush=True)
                with archive.open(source) as src, csv.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024**2)
                db.read_csv(
                    str(csv), sample_size=50000, buffer_size=4194304
                ).create_view("raw", replace=True)
                db.execute(f"CREATE TABLE {table} AS {query}")
                csv.unlink()
            db.sql(f"SELECT * FROM cards FULL JOIN pos USING ({KEY})").write_parquet(
                str(result)
            )
        result.replace(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("home.zip"))
    build(parser.parse_args().archive)
