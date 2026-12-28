"""Prior contract terms and application bursts, strictly before the current request."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import duckdb

from src.data import fetch

# Scheduled repayment relative to financed principal is a cost proxy. It
# ignores timing and subsequent payments. Revolving loans have no fixed term.
PROJECT = """
SELECT SK_ID_CURR, SK_ID_PREV, DAYS_DECISION d,
       NAME_CONTRACT_STATUS status,
       AMT_APPLICATION requested, AMT_CREDIT credit,
       CASE WHEN CNT_PAYMENT > 0 THEN CNT_PAYMENT END term,
       CASE WHEN AMT_CREDIT > 0 THEN AMT_APPLICATION / AMT_CREDIT END request_ratio,
       CASE WHEN AMT_CREDIT > 0 AND AMT_ANNUITY > 0 AND CNT_PAYMENT > 0
            THEN AMT_ANNUITY * CNT_PAYMENT / AMT_CREDIT - 1 END cost_ratio,
       CASE WHEN AMT_GOODS_PRICE > 0 THEN AMT_CREDIT / AMT_GOODS_PRICE END price_ratio,
       CODE_REJECT_REASON reason,
       NULLIF(NAME_YIELD_GROUP, 'XNA') yield_group,
       NAME_CONTRACT_TYPE = 'Cash loans' cash,
       NAME_CONTRACT_TYPE = 'Revolving loans' revolving,
       NAME_PRODUCT_TYPE = 'x-sell' cross_sell,
       NAME_PRODUCT_TYPE = 'walk-in' walk_in,
       NAME_PAYMENT_TYPE = 'Cash through the bank' bank_cash,
       CHANNEL_TYPE = 'Credit and cash offices' office,
       NAME_GOODS_CATEGORY = 'Mobile' mobile,
       PRODUCT_COMBINATION LIKE '%without interest' interest_free,
       NFLAG_INSURED_ON_APPROVAL insured
FROM raw
WHERE DAYS_DECISION < 0 AND SK_ID_CURR IS NOT NULL
"""

# Resolve ties using the prior ID only as a secondary sort key. A missing
# value on the last approval stays missing even when earlier values exist.
CONTRACTS = """
WITH events AS (
    SELECT *, status = 'Approved' ok, status = 'Refused' denied,
        row_number() OVER (PARTITION BY SK_ID_CURR, status
                           ORDER BY d DESC, SK_ID_PREV DESC) = 1 AS latest,
        count(*) OVER (PARTITION BY SK_ID_CURR ORDER BY d
                       RANGE BETWEEN CURRENT ROW AND CURRENT ROW) AS same_day,
        count(*) OVER (PARTITION BY SK_ID_CURR ORDER BY d
                       RANGE BETWEEN 29 PRECEDING AND CURRENT ROW) AS rolling
    FROM loans WHERE SK_ID_CURR % 8 = ?
)
SELECT SK_ID_CURR,
    count(*) FILTER (ok) AS loan_approved_count,
    count(*) FILTER (denied) AS loan_refused_count,
    avg((status = 'Canceled')::int) AS loan_canceled_share,
    avg((status = 'Unused offer')::int) AS loan_unused_share,
    count(DISTINCT d) AS loan_active_days,
    max(same_day) AS loan_peak_daily_count,
    max(rolling) AS loan_peak_30d_count,
    count(*) FILTER (d >= -30) AS loan_recent_30d_count,
    min(credit) FILTER (ok) AS loan_approved_credit_min,
    max(credit) FILTER (ok) AS loan_approved_credit_max,
    max(credit) FILTER (ok AND latest) AS loan_approved_credit_last,
    min(request_ratio) FILTER (ok) AS loan_approved_request_ratio_min,
    max(request_ratio) FILTER (ok) AS loan_approved_request_ratio_max,
    max(request_ratio) FILTER (ok AND latest) AS loan_approved_request_ratio_last,
    min(term) FILTER (ok) AS loan_approved_term_min,
    max(term) FILTER (ok) AS loan_approved_term_max,
    avg(term) FILTER (ok) AS loan_approved_term_mean,
    max(term) FILTER (ok AND latest) AS loan_approved_term_last,
    min(cost_ratio) FILTER (ok) AS loan_approved_cost_ratio_min,
    max(cost_ratio) FILTER (ok) AS loan_approved_cost_ratio_max,
    avg(cost_ratio) FILTER (ok) AS loan_approved_cost_ratio_mean,
    max(cost_ratio) FILTER (ok AND latest) AS loan_approved_cost_ratio_last,
    avg(price_ratio) FILTER (ok) AS loan_approved_price_ratio_mean,
    avg((request_ratio > 1)::int) FILTER (ok) AS loan_approved_shortfall_share,
    max(requested) FILTER (denied) AS loan_refused_request_max,
    max(requested) FILTER (denied AND latest) AS loan_refused_request_last,
    avg(request_ratio) FILTER (denied) AS loan_refused_request_ratio_mean,
    avg(term) FILTER (denied) AS loan_refused_term_mean,
    avg((reason = 'HC')::int) FILTER (denied) AS loan_refused_hc_share,
    avg((reason = 'LIMIT')::int) FILTER (denied) AS loan_refused_limit_share,
    avg((reason IN ('SCO', 'SCOFR'))::int) FILTER (denied) AS loan_refused_score_share,
    avg(cash::int) FILTER (denied) AS loan_refused_cash_share,
    avg((yield_group = 'high')::int) FILTER (denied) AS loan_refused_high_yield_share,
    avg((yield_group = 'high')::int) FILTER (ok) AS loan_approved_high_yield_share,
    max((yield_group = 'high')::int) FILTER (ok AND latest) AS loan_approved_high_yield_last,
    avg((yield_group = 'low_action')::int) FILTER (ok) AS loan_approved_low_action_share,
    avg(cash::int) FILTER (ok) AS loan_approved_cash_share,
    avg(revolving::int) FILTER (ok) AS loan_approved_revolving_share,
    avg(cross_sell::int) FILTER (ok) AS loan_approved_cross_sell_share,
    avg(walk_in::int) FILTER (ok) AS loan_approved_walk_in_share,
    avg(bank_cash::int) FILTER (ok) AS loan_approved_bank_cash_share,
    avg(office::int) FILTER (ok) AS loan_approved_office_share,
    avg(mobile::int) FILTER (ok) AS loan_approved_mobile_share,
    avg(interest_free::int) FILTER (ok) AS loan_approved_interest_free_share,
    avg(insured) FILTER (ok) AS loan_approved_insured_share
FROM events GROUP BY SK_ID_CURR
"""


def build(path: Path, output: Path = Path("artifacts/contracts_v3.parquet")):
    fetch(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage, ZipFile(path) as archive:
        csv = Path(stage) / "loans.csv"
        result = Path(stage) / "contracts.parquet"
        with archive.open("previous_application.csv") as src, csv.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1024**2)
        with duckdb.connect(str(Path(stage) / "contracts.db")) as db:
            db.execute(
                "SET threads=1; SET memory_limit='300MB'; SET preserve_insertion_order=false"
            )
            db.read_csv(str(csv), sample_size=50000, buffer_size=4194304).create_view(
                "raw"
            )
            db.execute("CREATE TABLE loans AS " + PROJECT)
            csv.unlink()
            # Assign each applicant to one partition to bound the two window sorts.
            for bucket in range(8):
                statement = (
                    "INSERT INTO features " if bucket else "CREATE TABLE features AS "
                )
                db.execute(statement + CONTRACTS, [bucket])
            db.table("features").write_parquet(str(result))
            print("Contract features", len(db.table("features").columns) - 1)
            print(
                "Prior applicants",
                db.execute("SELECT count(*) FROM features").fetchone()[0],
            )
        result.replace(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("home.zip"))
    build(parser.parse_args().archive)
