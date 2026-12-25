import hashlib
from zipfile import ZipFile

import duckdb
import pytest

from src import data
from src.history_v2 import build


@pytest.fixture(scope="module")
def histories(tmp_path_factory):
    root = tmp_path_factory.mktemp("history")
    source = root / "fixture.zip"
    output = root / "features.parquet"
    with ZipFile(source, "w") as archive:
        archive.writestr(
            "previous_application.csv",
            """SK_ID_CURR,SK_ID_PREV,DAYS_DECISION,NAME_CONTRACT_STATUS,NAME_CONTRACT_TYPE,NAME_PRODUCT_TYPE,CHANNEL_TYPE,NAME_YIELD_GROUP,AMT_CREDIT,AMT_ANNUITY,CNT_PAYMENT,AMT_APPLICATION,RATE_DOWN_PAYMENT
1,10,-366,Approved,Cash loans,walk-in,Contact center,low,200,40,6,100,0.1
1,11,-365,Refused,Cash loans,walk-in,Contact center,high,0,0,0,50,
1,12,-1,Refused,Revolving loans,walk-in,Contact center,low,50,10,5,40,
1,13,-1,Approved,Cash loans,x-sell,Credit and cash offices,high,100,20,5,90,0
1,14,0,Refused,Revolving loans,walk-in,Contact center,low,90,10,9,50,
2,15,-90,Refused,Revolving loans,walk-in,Contact center,low,0,0,0,80,
4,16,1,Refused,Revolving loans,walk-in,Contact center,low,200,50,4,60,
""",
        )
        archive.writestr(
            "installments_payments.csv",
            """SK_ID_CURR,DAYS_ENTRY_PAYMENT,DAYS_INSTALMENT,AMT_PAYMENT,AMT_INSTALMENT
1,-366,-367,20,20
1,-365,-355,30,30
1,-90,-97,15,30
1,-89,-97,15,30
1,0,-10,99,30
1,-2,1,99,30
1,,-5,99,30
3,-1,-1,5,0
4,1,-2,5,5
""",
        )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            data, "EXPECTED_SHA256", hashlib.sha256(source.read_bytes()).hexdigest()
        )
        build(source, output)
    with duckdb.connect() as db:
        result = db.read_parquet(str(output))
        assert result.columns[0] == "SK_ID_CURR"
        assert len(result.columns) == 49
        assert all(c.startswith(("h2_", "h3_")) for c in result.columns[1:])
        assert all(t.id in {"integer", "bigint", "double"} for t in result.types)
        rows = result.fetchall()
        assert len(rows) == 4
        return {row[0]: dict(zip(result.columns, row)) for row in rows}


def test_decision_windows_and_same_day_tie(histories):
    row = histories[1]
    assert row["h2_recent_count"] == 3
    assert row["h2_recent_refusals"] == 2
    assert row["h2_recent_refusal_delta"] == pytest.approx(2 / 3)
    assert row["h2_days_since_refusal"] == 1
    assert row["h2_latest_approved"] == 1
    assert row["h2_latest_cross_sell"] == row["h2_latest_office"] == 1
    assert row["h2_latest_requested_ratio"] == pytest.approx(0.9)
    assert histories[2]["h2_latest_requested_ratio"] is None


def test_split_entries_and_payment_windows(histories):
    row = histories[1]
    assert row["h3_recent_count"] == 3
    assert row["h3_recent_90d_count"] == 2
    assert row["h3_recent_late_share"] == pytest.approx(2 / 3)
    assert row["h3_recent_late_delta"] == pytest.approx(-1 / 3)
    assert row["h3_mean_days_early"] == 10
    assert row["h3_recent_sum_amount"] == 60
    assert row["h3_days_since_7d_late"] == 89
    assert histories[3]["h3_recent_paid_ratio"] is None


def test_absent_and_future_histories(histories):
    assert set(histories) == {1, 2, 3, 4}
    assert histories[2]["h3_recent_count"] is None
    assert histories[3]["h2_recent_count"] is None
    assert histories[4]["h2_recent_count"] == histories[4]["h3_recent_count"] == 0
    assert histories[4]["h2_latest_refused"] is None
    assert histories[4]["h3_mean_delay"] is None
