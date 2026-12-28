"""Bureau loans and completed statement months before the application."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import duckdb

from src.data import fetch

# Exclude loan snapshots updated on/after the application. Contractual
# maturities can extend into the future. Actual closures cannot.
LOANS = """
SELECT SK_ID_CURR, SK_ID_BUREAU, DAYS_CREDIT AS opened,
    DAYS_CREDIT_UPDATE AS updated, DAYS_ENDDATE_FACT AS closed_day,
    DAYS_CREDIT_ENDDATE AS maturity,
    DAYS_CREDIT_ENDDATE - DAYS_CREDIT AS term,
    CREDIT_ACTIVE = 'Active' AS active, CREDIT_ACTIVE = 'Closed' AS closed,
    DAYS_CREDIT >= -365 AS recent, CREDIT_TYPE = 'Credit card' AS card,
    CREDIT_TYPE = 'Consumer credit' AS consumer,
    CREDIT_TYPE = 'Mortgage' AS mortgage, CREDIT_TYPE = 'Car loan' AS auto_loan,
    AMT_CREDIT_SUM AS credit, AMT_CREDIT_SUM_DEBT AS debt,
    AMT_CREDIT_SUM_LIMIT AS credit_limit, AMT_ANNUITY AS annuity,
    AMT_CREDIT_SUM_OVERDUE AS overdue, AMT_CREDIT_MAX_OVERDUE AS worst_overdue,
    CREDIT_DAY_OVERDUE AS days_late
FROM raw
WHERE DAYS_CREDIT < 0 AND DAYS_CREDIT_UPDATE < 0
  AND (DAYS_ENDDATE_FACT IS NULL OR DAYS_ENDDATE_FACT < 0)
"""

# Match observed balances and credit amounts before dividing their totals.
PORTFOLIO = """
SELECT SK_ID_CURR,
    count(*) AS bur_loans,
    count(*) FILTER (active) AS bur_active_count,
    count(*) FILTER (closed) AS bur_closed_count,
    avg(active::int) AS bur_active_share,
    count(*) FILTER (recent) AS bur_recent_count,
    count(*) FILTER (opened >= -90) AS bur_90d_count,
    count(*) FILTER (active AND recent) AS bur_recent_active_count,
    avg(recent::int) AS bur_recent_share,
    count(*) FILTER (closed_day >= -365) AS bur_recent_closures,
    -max(opened) FILTER (active) AS bur_days_since_active_open,
    -max(closed_day) AS bur_days_since_close,
    -max(updated) AS bur_days_since_update,
    -avg(updated) FILTER (active) AS bur_active_mean_update_age,
    avg(term) FILTER (term > 0) AS bur_mean_term,
    max(term) FILTER (term > 0) AS bur_longest_term,
    avg(closed_day - opened) FILTER (closed_day >= opened) AS bur_mean_days_to_close,
    avg((closed_day < maturity)::int) FILTER (closed) AS bur_early_close_share,
    avg(maturity - closed_day) FILTER (closed) AS bur_mean_days_saved,
    avg(maturity) FILTER (active) AS bur_active_mean_days_to_end,
    max(maturity) FILTER (active) AS bur_active_max_days_to_end,
    count(*) FILTER (active AND maturity BETWEEN 0 AND 365) AS bur_maturing_1y_count,
    count(*) FILTER (active AND maturity < 0) AS bur_past_maturity_count,
    count(*) FILTER (active AND card) AS bur_active_cards,
    count(*) FILTER (active AND consumer) AS bur_active_consumer,
    count(*) FILTER (mortgage) AS bur_mortgages,
    count(*) FILTER (auto_loan) AS bur_auto_loans,
    sum(credit) FILTER (active) AS bur_active_credit,
    sum(debt) FILTER (active) AS bur_active_debt,
    max(debt) FILTER (active) AS bur_largest_active_debt,
    sum(annuity) FILTER (active) AS bur_active_annuity,
    sum(credit_limit) FILTER (active AND card) AS bur_card_limit,
    sum(debt) FILTER (active AND card) AS bur_card_debt,
    sum(credit) FILTER (recent) AS bur_recent_credit,
    sum(debt) FILTER (active AND recent) AS bur_recent_active_debt,
    sum(debt) FILTER (active AND credit > 0)
      / nullif(sum(credit) FILTER (active AND credit > 0 AND debt IS NOT NULL), 0) AS bur_active_debt_ratio,
    avg(debt/nullif(credit,0)) FILTER (active AND card) AS bur_card_mean_debt_ratio,
    avg((debt IS NULL)::int) FILTER (active) AS bur_missing_debt_share,
    avg((maturity IS NULL)::int) AS bur_missing_maturity_share,
    count(*) FILTER (days_late > 0 OR overdue > 0) AS bur_overdue_count,
    sum(overdue) AS bur_overdue_amount,
    max(worst_overdue) AS bur_max_overdue_amount,
    avg((worst_overdue > 0)::int) AS bur_past_overdue_share
FROM loans GROUP BY SK_ID_CURR
"""

# Each row is a loan-month. C means closed and X means unknown. Both
# contribute to coverage statistics only, never to the delinquency rates.
BALANCES = """
WITH statements AS (
    SELECT l.SK_ID_CURR, r.SK_ID_BUREAU, r.MONTHS_BALANCE AS m,
        r.STATUS = 'X' AS unknown_status, r.STATUS = 'C' AS closed,
        try_cast(r.STATUS AS TINYINT) AS severity
    FROM raw r JOIN loans l USING (SK_ID_BUREAU)
    WHERE r.MONTHS_BALANCE < 0
)
SELECT SK_ID_CURR,
    count(*) AS bur_statement_count,
    count(distinct SK_ID_BUREAU) AS bur_loans_with_statements,
    count(severity) AS bur_rated_count,
    avg(unknown_status::int) AS bur_unknown_share,
    avg(closed::int) AS bur_closed_month_share,
    -max(m) FILTER (severity IS NOT NULL) AS bur_months_since_rating,
    -max(m) FILTER (severity > 0) AS bur_months_since_late,
    -max(m) FILTER (severity >= 2) AS bur_months_since_severe,
    max(severity) AS bur_max_severity,
    avg((severity > 0)::int) AS bur_late_share,
    avg((severity >= 2)::int) AS bur_severe_share,
    count(severity) FILTER (m >= -12) AS bur_12m_rated_count,
    max(severity) FILTER (m >= -12) AS bur_12m_max_severity,
    max(severity) FILTER (m >= -3) AS bur_3m_max_severity,
    avg((severity > 0)::int) FILTER (m >= -3) AS bur_3m_late_share,
    avg((severity > 0)::int) FILTER (m >= -12) AS bur_12m_late_share,
    avg((severity >= 2)::int) FILTER (m >= -12) AS bur_12m_severe_share,
    avg((severity > 0)::int) FILTER (m >= -12)
      - avg((severity > 0)::int) FILTER (m < -12) AS bur_12m_late_delta
FROM statements GROUP BY SK_ID_CURR
"""


def build(path: Path, output: Path = Path("artifacts/bureau_v3.parquet")):
    fetch(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage, ZipFile(path) as archive:
        result = Path(stage) / "features.parquet"
        with duckdb.connect(str(Path(stage) / "bureau.db")) as db:
            db.execute(
                "SET memory_limit='400MB'; SET threads=1; SET preserve_insertion_order=false"
            )
            for name, table, query in [
                ("bureau", "loans", LOANS),
                ("bureau_balance", "monthly", BALANCES),
            ]:
                print(f"Summarizing {name}", flush=True)
                csv = Path(stage) / (name + ".csv")
                with archive.open(csv.name) as src, csv.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024**2)
                db.read_csv(
                    str(csv), sample_size=50000, buffer_size=4194304
                ).create_view("raw", replace=True)
                db.execute(f"CREATE TABLE {table} AS {query}")
                csv.unlink()
            db.execute(f"CREATE TABLE portfolio AS {PORTFOLIO}")
            db.sql(
                "SELECT * FROM portfolio LEFT JOIN monthly USING (SK_ID_CURR)"
            ).write_parquet(str(result))
        result.replace(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("home.zip"))
    build(parser.parse_args().archive)
