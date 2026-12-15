"""One row per applicant. Keep protected attributes separate for auditing."""
import polars as pl
from src.data import KEY,read

def applications(z):
    a=read(z,"application_train")
    assert a[KEY].n_unique()==a.height and a[KEY].null_count()==0
    assert set(a["TARGET"])=={0,1}
    a=a.with_columns(pl.col("DAYS_EMPLOYED").replace(365243,None))
    a.select(pl.all().null_count()).transpose(include_header=True,header_name="column",column_names=["missing"]).sort("missing",descending=True).write_json("reports/missing.json")
    return a.with_columns(
        (pl.col("AMT_CREDIT")/pl.col("AMT_INCOME_TOTAL")).alias("credit_income"),
        (pl.col("AMT_ANNUITY")/pl.col("AMT_INCOME_TOTAL")).alias("payment_income"),
        (pl.col("AMT_CREDIT")/pl.col("AMT_ANNUITY")).alias("term_proxy"),
        pl.mean_horizontal("EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3").alias("external_mean"),
        pl.sum_horizontal(pl.all().is_null().cast(pl.Int32)).alias("missing_fields"))
