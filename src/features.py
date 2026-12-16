"""Bound memory by staging one CSV at a time and aggregating before joins."""

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import duckdb

from src.data import KEY, fetch

HISTORY = {
    "bureau": "DAYS_CREDIT CREDIT_DAY_OVERDUE AMT_CREDIT_SUM AMT_CREDIT_SUM_DEBT CNT_CREDIT_PROLONG",
    "previous_application": "AMT_APPLICATION AMT_CREDIT AMT_ANNUITY DAYS_DECISION CNT_PAYMENT",
    "installments_payments": "DAYS_INSTALMENT AMT_INSTALMENT AMT_PAYMENT",
    "POS_CASH_balance": "SK_DPD SK_DPD_DEF MONTHS_BALANCE CNT_INSTALMENT_FUTURE",
    "credit_card_balance": "AMT_BALANCE AMT_CREDIT_LIMIT_ACTUAL AMT_DRAWINGS_CURRENT SK_DPD",
}
EXTRA = {
    "installments_payments": ",avg((DAYS_ENTRY_PAYMENT>DAYS_INSTALMENT)::int) late_share,avg(AMT_PAYMENT/nullif(AMT_INSTALMENT,0)) paid_ratio",
    "previous_application": ",avg((NAME_CONTRACT_STATUS='Refused')::int) refusal_share",
    "bureau": ",sum(AMT_CREDIT_SUM_DEBT)/nullif(sum(AMT_CREDIT_SUM),0) debt_share",
}


def build(path):
    Path("artifacts").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    meta = {"sha256": fetch(path), "rows": {}}
    with TemporaryDirectory(dir="artifacts") as folder:
        stage = Path(folder).resolve().relative_to(Path.cwd().resolve())
        _aggregate(path, stage, meta)
        # Keep the last successful feature file intact if validation fails.
        (stage / "features.parquet").replace("artifacts/features.parquet")
        (stage / "source.json").write_text(json.dumps(meta, indent=2))
        (stage / "source.json").replace("reports/source.json")


def _aggregate(path, stage, meta):
    with (
        ZipFile(path) as z,
        duckdb.connect(str(stage / "temp.db")) as db,
    ):
        q = db.execute
        q(
            "set memory_limit='1150MB'; set threads=2; set preserve_insertion_order=false"
        )
        csv = stage / "table.csv"
        for i, table in enumerate(["application_train", *HISTORY]):
            (name,) = [
                n
                for n in z.namelist()
                if Path(n).name.lower() == table.lower() + ".csv"
            ]
            with z.open(name) as f, csv.open("wb") as g:
                shutil.copyfileobj(f, g, 1024**2)
            print(table, flush=True)
            q(
                f"create or replace view raw as select * from read_csv('{csv.as_posix()}', sample_size=50000,buffer_size=4194304)"
            )
            if i == 0:
                n, unique, valid = q(
                    "select count(*),count(distinct SK_ID_CURR),count(*) filter(TARGET in (0,1)) from raw"
                ).fetchone()
                if n == 0 or not n == unique == valid:
                    raise ValueError(
                        "Expected unique, non-null applicant IDs and binary labels"
                    )
                meta["rows"][table] = n
                cols = [
                    r[0]
                    for r in q("describe raw").fetchall()
                    if r[1] in ("BIGINT", "DOUBLE") and r[0] != "DAYS_BIRTH"
                ]
                cols[cols.index("DAYS_EMPLOYED")] = (
                    "nullif(DAYS_EMPLOYED,365243) as DAYS_EMPLOYED"
                )
                q(f"""create or replace table base as select {",".join(cols)},
                CODE_GENDER, floor(-DAYS_BIRTH/3652.5)*10 age_band,
                AMT_CREDIT/nullif(AMT_INCOME_TOTAL,0) credit_income,
                AMT_ANNUITY/nullif(AMT_INCOME_TOTAL,0) payment_income,
                AMT_CREDIT/nullif(AMT_ANNUITY,0) term_proxy,
                list_avg([EXT_SOURCE_1,EXT_SOURCE_2,EXT_SOURCE_3]) external_mean from raw""")
                meta["base"] = len(cols) + 4
            else:
                fields = ",".join(
                    f"{op}({c}) h{i}_{c}_{op}"
                    for c in HISTORY[table].split()
                    for op in ["min", "max", "avg", "stddev_pop", "sum"]
                )
                q(
                    f"create or replace table h{i} as select {KEY},count(*) h{i}_count,{fields}{EXTRA.get(table, '')} from raw group by 1"
                )
                meta["rows"][table] = q(f"select sum(h{i}_count) from h{i}").fetchone()[
                    0
                ]
            csv.unlink()
        q("checkpoint")
        joins = " ".join(
            f"left join h{i} using({KEY})" for i in range(1, len(HISTORY) + 1)
        )
        output = (stage / "features.parquet").as_posix()
        q(f"copy (select * from base {joins}) to '{output}' (format parquet)")
        if q(
            f"select count(*), count(distinct SK_ID_CURR) from '{output}'"
        ).fetchone() != (n, n):
            raise ValueError("History joins changed the applicant grain")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "home.zip"))
