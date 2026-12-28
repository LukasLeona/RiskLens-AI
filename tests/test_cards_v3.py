"""Offline tests of the two monthly history tables and their join."""

from zipfile import ZipFile

import duckdb
import pytest

from src import cards_v3

CARD_SAMPLE = """SK_ID_CURR,MONTHS_BALANCE,NAME_CONTRACT_STATUS,AMT_BALANCE,AMT_CREDIT_LIMIT_ACTUAL,AMT_DRAWINGS_ATM_CURRENT,AMT_DRAWINGS_CURRENT,AMT_PAYMENT_TOTAL_CURRENT,AMT_INST_MIN_REGULARITY,SK_DPD,SK_DPD_DEF
101,-1,Active,90,100,30,40,5,10,31,7
101,-6,Completed,110,100,0,60,20,10,0,0
101,-7,Active,25,100,,100,100,0,0,0
101,-13,Active,0,0,0,0,0,0,92,40
101,0,Active,1000,100,100,100,0,10,200,200
102,-8,Active,10,0,0,0,0,0,0,0
104,1,Active,100,100,100,100,0,10,20,5
"""

POS_SAMPLE = """SK_ID_CURR,MONTHS_BALANCE,NAME_CONTRACT_STATUS,CNT_INSTALMENT,CNT_INSTALMENT_FUTURE,SK_DPD,SK_DPD_DEF
101,-1,Completed,10,0,0,0
101,-6,Active,10,6,3,1
101,-12,Active,10,8,42,12
101,-13,Active,10,9,31,5
101,1,Active,1000,999,999,999
103,-2,Active,0,0,0,0
104,0,Completed,50,0,0,0
"""


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    folder = tmp_path_factory.mktemp("card_snapshots")
    archive = folder / "history.zip"
    output = folder / "cards.parquet"
    with ZipFile(archive, "w") as z:
        z.writestr("credit_card_balance.csv", CARD_SAMPLE)
        z.writestr("POS_CASH_balance.csv", POS_SAMPLE)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cards_v3, "fetch", lambda path: "test-digest")
        cards_v3.build(archive, output)
    with duckdb.connect(config={"threads": 1}) as db:
        table = db.read_parquet(str(output))
        assert table.columns[0] == "SK_ID_CURR"
        assert all(c.startswith(("card_", "pos_")) for c in table.columns[1:])
        values = table.fetchall()
        assert len(values) == 3
        return {row[0]: dict(zip(table.columns, row)) for row in values}


def test_card_windows_and_denominators(rows):
    row = rows[101]
    assert row["card_months_since_seen"] == 1
    assert row["card_snapshots_6m"] == 2
    assert row["card_utilization_6m"] == 1
    assert row["card_utilization_delta"] == 0.75
    assert row["card_over_limit_share"] == pytest.approx(1 / 3)
    assert row["card_under_min_share"] == 0.5
    assert row["card_payment_to_minimum"] == 1.25
    # The row with unknown ATM amount must not inflate the denominator.
    assert row["card_atm_draw_share"] == 0.3
    assert row["card_max_dpd_6m"] == 31
    assert row["card_30d_late_share_12m"] == pytest.approx(1 / 3)


def test_pos_recent_vs_prior(rows):
    row = rows[101]
    assert row["pos_snapshots_6m"] == 2
    assert row["pos_active_snapshots_6m"] == 1
    assert row["pos_months_since_completed"] == 1
    assert row["pos_months_since_late"] == 6
    assert row["pos_max_dpd_6m"] == 3
    assert row["pos_remaining_delta"] == -5
    assert row["pos_remaining_fraction_delta"] == pytest.approx(-0.5)
    assert row["pos_30d_late_share_12m"] == pytest.approx(1 / 3)


def test_partial_histories_and_unknown_ratios(rows):
    assert set(rows) == {101, 102, 103}
    assert rows[102]["pos_snapshots_6m"] is None
    assert rows[102]["card_snapshots_6m"] == 0
    assert rows[102]["card_utilization_mean"] is None
    assert rows[102]["card_payment_to_minimum"] is None
    assert rows[103]["card_snapshots_6m"] is None
    assert rows[103]["pos_remaining_delta"] is None
    assert rows[103]["pos_remaining_fraction_6m"] is None
