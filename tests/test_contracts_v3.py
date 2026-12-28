"""Small prior decisions fixture. No applicant labels or repayment records needed."""

import hashlib
from zipfile import ZipFile

import duckdb
import pytest

from src import data
from src.contracts_v3 import build


@pytest.fixture(scope="module")
def loans(tmp_path_factory):
    root = tmp_path_factory.mktemp("contracts")
    source = root / "history.zip"
    output = root / "features.parquet"
    with ZipFile(source, "w") as archive:
        archive.writestr(
            "previous_application.csv",
            """SK_ID_CURR,SK_ID_PREV,DAYS_DECISION,NAME_CONTRACT_STATUS,AMT_APPLICATION,AMT_CREDIT,AMT_ANNUITY,AMT_GOODS_PRICE,CNT_PAYMENT,CODE_REJECT_REASON,NAME_YIELD_GROUP,NAME_CONTRACT_TYPE,NAME_PRODUCT_TYPE,NAME_PAYMENT_TYPE,CHANNEL_TYPE,NAME_GOODS_CATEGORY,PRODUCT_COMBINATION,NFLAG_INSURED_ON_APPROVAL
1,10,-31,Approved,80,100,10,80,12,XAP,high,Cash loans,x-sell,Cash through the bank,Credit and cash offices,Mobile,POS mobile with interest,1
1,11,-30,Refused,250,200,15,250,18,SCOFR,high,Cash loans,walk-in,XNA,Stone,XNA,Cash,
1,13,-1,Approved,240,200,60,200,4,XAP,low_action,Consumer loans,XNA,XNA,Stone,Mobile,POS mobile without interest,0
1,12,-1,Approved,125,150,30,100,5,XAP,high,Cash loans,x-sell,XNA,Stone,XNA,Cash,0
1,14,-1,Refused,100,0,0,0,6,LIMIT,XNA,Cash loans,x-sell,XNA,Stone,XNA,Cash,
1,15,0,Approved,900,900,100,900,24,XAP,high,Cash loans,x-sell,XNA,Stone,XNA,Cash,1
2,16,-5,Approved,100,100,10,0,10,XAP,high,Cash loans,walk-in,XNA,Stone,XNA,Cash,0
2,17,-3,Approved,0,0,0,0,0,XAP,XNA,Revolving loans,XNA,XNA,Stone,XNA,Cards,0
3,18,1,Refused,100,90,50,100,3,HC,high,Cash loans,x-sell,XNA,Stone,XNA,Cash,
4,19,-5,Canceled,0,0,0,0,0,XNA,XNA,Cash loans,XNA,XNA,Stone,XNA,Cash,
4,20,-3,Unused offer,50,50,10,50,6,CLIENT,high,Cash loans,x-sell,XNA,Stone,XNA,Cash,
""",
        )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            data, "EXPECTED_SHA256", hashlib.sha256(source.read_bytes()).hexdigest()
        )
        build(source, output)
    with duckdb.connect() as db:
        table = db.read_parquet(str(output))
        assert table.columns[0] == "SK_ID_CURR"
        assert len(table.columns) == 46
        assert all(c.startswith("loan_") for c in table.columns[1:])
        assert all(t.id in {"integer", "bigint", "double"} for t in table.types)
        rows = table.fetchall()
        assert len(rows) == 3
        return {r[0]: dict(zip(table.columns, r)) for r in rows}


def test_rolling_boundaries_and_status(loans):
    assert set(loans) == {1, 2, 4}
    row = loans[1]
    assert row["loan_active_days"] == 3
    assert row["loan_peak_daily_count"] == 3
    assert row["loan_peak_30d_count"] == row["loan_recent_30d_count"] == 4
    assert row["loan_approved_count"] == 3
    assert row["loan_refused_count"] == 2
    assert loans[4]["loan_unused_share"] == loans[4]["loan_canceled_share"] == 0.5


def test_approvals_and_refusals_stay_separate(loans):
    row = loans[1]
    assert row["loan_approved_credit_last"] == 200
    assert row["loan_approved_request_ratio_last"] == pytest.approx(1.2)
    assert row["loan_approved_term_last"] == 4
    assert row["loan_approved_cost_ratio_min"] == 0
    assert row["loan_approved_cost_ratio_last"] == pytest.approx(0.2)
    assert row["loan_approved_interest_free_share"] == pytest.approx(1 / 3)
    assert row["loan_approved_bank_cash_share"] == pytest.approx(1 / 3)
    assert row["loan_refused_request_ratio_mean"] == 1.25
    assert row["loan_refused_request_last"] == 100
    assert row["loan_refused_score_share"] == row["loan_refused_limit_share"] == 0.5


def test_no_fixed_term_or_invalid_denominator(loans):
    row = loans[2]
    assert row["loan_approved_term_last"] is None
    assert row["loan_approved_cost_ratio_last"] is None
    assert row["loan_approved_cost_ratio_mean"] == 0
    assert row["loan_approved_price_ratio_mean"] is None
    assert row["loan_approved_request_ratio_last"] is None
    assert row["loan_approved_high_yield_last"] is None
    assert row["loan_refused_hc_share"] is None
