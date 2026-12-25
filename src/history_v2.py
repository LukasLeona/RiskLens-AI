"""Time-windowed history features as of the day before each application."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import duckdb

from src.data import fetch

# Keep the original customer universe. Only decisions strictly in the past
# enter summaries. SK_ID_PREV breaks ties, never entering the feature matrix.
PREVIOUS = """
WITH loans AS (
    SELECT SK_ID_CURR, DAYS_DECISION d,
        row_number() OVER (
            PARTITION BY SK_ID_CURR ORDER BY
            CASE WHEN DAYS_DECISION < 0 THEN DAYS_DECISION END DESC NULLS LAST,
            SK_ID_PREV DESC
        ) AS recency,
        (NAME_CONTRACT_STATUS = 'Refused')::int refused,
        (NAME_CONTRACT_STATUS = 'Approved')::int approved,
        (NAME_CONTRACT_TYPE = 'Cash loans')::int cash,
        (NAME_CONTRACT_TYPE = 'Revolving loans')::int revolving,
        (NAME_PRODUCT_TYPE = 'x-sell')::int cross_sell,
        (CHANNEL_TYPE = 'Credit and cash offices')::int office,
        (NAME_YIELD_GROUP = 'high')::int high_yield,
        AMT_CREDIT credit, AMT_ANNUITY annuity, CNT_PAYMENT term,
        AMT_APPLICATION/nullif(AMT_CREDIT,0) requested_ratio,
        AMT_ANNUITY/nullif(AMT_CREDIT,0) installment_ratio,
        RATE_DOWN_PAYMENT down_rate
    FROM raw
), history AS (
    SELECT *, d < 0 AS known, d BETWEEN -365 AND -1 AS recent,
           d < 0 AND recency = 1 AS latest
    FROM loans
)
SELECT SK_ID_CURR,
    count(*) FILTER (recent) AS h2_recent_count,
    count(*) FILTER (d BETWEEN -90 AND -1) AS h2_recent_90d_count,
    count(*) FILTER (recent AND refused=1) AS h2_recent_refusals,
    avg(refused) FILTER (recent) AS h2_recent_refusal_share,
    avg(refused) FILTER (recent) - avg(refused) FILTER (d < -365) AS h2_recent_refusal_delta,
    avg(approved) FILTER (recent) AS h2_recent_approval_share,
    avg(credit) FILTER (recent AND approved=1) AS h2_recent_approved_credit,
    avg(annuity) FILTER (recent AND approved=1) AS h2_recent_approved_annuity,
    avg(term) FILTER (recent AND approved=1) AS h2_recent_approved_term,
    avg(requested_ratio) FILTER (known AND approved=1) AS h2_approved_requested_ratio,
    avg(installment_ratio) FILTER (known AND approved=1) AS h2_approved_installment_ratio,
    avg(down_rate) FILTER (known AND approved=1) AS h2_approved_down_rate,
    -max(d) FILTER (known AND refused=1) AS h2_days_since_refusal,
    -max(d) FILTER (known AND approved=1) AS h2_days_since_approval,
    max(refused) FILTER (latest) AS h2_latest_refused,
    max(approved) FILTER (latest) AS h2_latest_approved,
    max(cash) FILTER (latest) AS h2_latest_cash,
    max(revolving) FILTER (latest) AS h2_latest_revolving,
    max(cross_sell) FILTER (latest) AS h2_latest_cross_sell,
    max(office) FILTER (latest) AS h2_latest_office,
    max(high_yield) FILTER (latest) AS h2_latest_high_yield,
    max(credit) FILTER (latest) AS h2_latest_credit,
    max(term) FILTER (latest) AS h2_latest_term,
    max(requested_ratio) FILTER (latest) AS h2_latest_requested_ratio,
    max(installment_ratio) FILTER (latest) AS h2_latest_installment_ratio
FROM history GROUP BY SK_ID_CURR
"""

# Each observed payment entry counts once. Split payments can contribute
# several entries, so row amounts do not measure missed installments.
INSTALLMENTS = """
WITH payments AS (
    SELECT SK_ID_CURR, DAYS_ENTRY_PAYMENT p,
        DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT AS delay,
        DAYS_INSTALMENT < 0 AND DAYS_ENTRY_PAYMENT < 0 AS observed,
        AMT_PAYMENT amount, AMT_PAYMENT/nullif(AMT_INSTALMENT,0) paid_ratio
    FROM raw
), history AS (
    SELECT *, observed AND p >= -365 AS recent, observed AND p < -365 AS older,
            (delay > 0)::int late, (delay < 0)::int early
    FROM payments
)
SELECT SK_ID_CURR,
    count(*) FILTER (recent) AS h3_recent_count,
    count(*) FILTER (observed AND p >= -90) AS h3_recent_90d_count,
    -max(p) FILTER (observed) AS h3_days_since_payment,
    -max(p) FILTER (observed AND late=1) AS h3_days_since_late,
    -max(p) FILTER (observed AND delay>=7) AS h3_days_since_7d_late,
    avg(delay) FILTER (observed) AS h3_mean_delay,
    max(delay) FILTER (observed) AS h3_max_delay,
    avg(early) FILTER (observed) AS h3_early_share,
    avg(-delay) FILTER (observed AND early=1) AS h3_mean_days_early,
    avg(delay) FILTER (recent) AS h3_recent_mean_delay,
    max(delay) FILTER (recent) AS h3_recent_max_delay,
    stddev_pop(delay) FILTER (recent) AS h3_recent_delay_std,
    avg(late) FILTER (recent) AS h3_recent_late_share,
    avg(late) FILTER (observed AND p >= -90) AS h3_recent_90d_late_share,
    avg((delay>=7)::int) FILTER (recent) AS h3_recent_7d_late_share,
    avg(early) FILTER (recent) AS h3_recent_early_share,
    avg((delay<=-7)::int) FILTER (recent) AS h3_recent_7d_early_share,
    avg(amount) FILTER (recent) AS h3_recent_mean_amount,
    sum(amount) FILTER (recent) AS h3_recent_sum_amount,
    avg(paid_ratio) FILTER (recent) AS h3_recent_paid_ratio,
    avg(late) FILTER (recent) - avg(late) FILTER (older) AS h3_recent_late_delta,
    avg(delay) FILTER (recent) - avg(delay) FILTER (older) AS h3_recent_delay_delta,
    avg(amount) FILTER (recent) / nullif(avg(amount) FILTER (older),0) AS h3_recent_amount_ratio
FROM history GROUP BY SK_ID_CURR
"""


def build(path: Path, output: Path = Path("artifacts/history_v2.parquet")):
    fetch(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage, ZipFile(path) as archive:
        csv = Path(stage) / "history.csv"
        result = Path(stage) / "features.parquet"
        with duckdb.connect(str(Path(stage) / "history.db")) as db:
            db.execute(
                "SET memory_limit='390MB'; SET threads=2; SET preserve_insertion_order=false"
            )
            for name, table, query in [
                ("previous_application", "loans", PREVIOUS),
                ("installments_payments", "payments", INSTALLMENTS),
            ]:
                print(f"Summarizing {name}", flush=True)
                with archive.open(name + ".csv") as src, csv.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024**2)
                db.read_csv(
                    str(csv), sample_size=50000, buffer_size=4194304
                ).create_view("raw", replace=True)
                db.execute(f"CREATE TABLE {table} AS {query}")
                csv.unlink()
            db.sql(
                "SELECT * FROM loans FULL JOIN payments USING (SK_ID_CURR)"
            ).write_parquet(str(result))
        result.replace(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("home.zip"))
    build(parser.parse_args().archive)
