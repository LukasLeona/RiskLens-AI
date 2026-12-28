import hashlib
from zipfile import ZipFile

import duckdb
import pytest

from src import data
from src.bureau_v3 import build


@pytest.fixture(scope="module")
def bureau(tmp_path_factory):
    root = tmp_path_factory.mktemp("bureau")
    source = root / "fixture.zip"
    output = root / "features.parquet"
    with ZipFile(source, "w") as archive:
        archive.writestr(
            "bureau.csv",
            """SK_ID_CURR,SK_ID_BUREAU,DAYS_CREDIT,DAYS_CREDIT_UPDATE,DAYS_ENDDATE_FACT,DAYS_CREDIT_ENDDATE,CREDIT_ACTIVE,CREDIT_TYPE,AMT_CREDIT_SUM,AMT_CREDIT_SUM_DEBT,AMT_CREDIT_SUM_LIMIT,AMT_ANNUITY,AMT_CREDIT_SUM_OVERDUE,AMT_CREDIT_MAX_OVERDUE,CREDIT_DAY_OVERDUE
1,10,-365,-20,,365,Active,Credit card,100,20,80,10,0,5,0
1,11,-90,-1,,700,Active,Consumer credit,200,,,5,0,0,0
1,12,-400,-5,-50,-20,Closed,Mortgage,400,0,,15,0,,0
1,13,-50,0,,300,Active,Car loan,500,400,,40,0,0,0
1,14,-200,-1,5,-50,Closed,Credit card,800,20,,10,0,0,0
2,20,-401,-20,,,Active,Car loan,0,0,,0,0,,0
3,30,-1,-1,,30,Active,Credit card,200,40,,50,1,20,7
4,40,0,-1,,20,Active,Credit card,200,40,,50,1,20,7
5,50,-5,1,,20,Active,Credit card,200,40,,50,1,20,7
""",
        )
        archive.writestr(
            "bureau_balance.csv",
            """SK_ID_BUREAU,MONTHS_BALANCE,STATUS
10,-13,0
10,-12,2
10,-3,1
10,-2,X
10,-1,0
10,0,5
10,1,5
11,-2,C
13,-1,5
14,-1,5
30,-1,X
30,-2,C
90,-3,5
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
        assert len(result.columns) == 61
        assert all(c.startswith("bur_") for c in result.columns[1:])
        assert all(
            t.id in {"integer", "tinyint", "bigint", "hugeint", "double"}
            for t in result.types
        )
        rows = result.fetchall()
        assert len(rows) == 3
        return {row[0]: dict(zip(result.columns, row)) for row in rows}


def test_observation_cutoff_and_scheduled_maturities(bureau):
    assert set(bureau) == {1, 2, 3}
    row = bureau[1]
    assert row["bur_loans"] == 3
    assert row["bur_active_count"] == 2
    assert row["bur_closed_count"] == 1
    assert row["bur_recent_count"] == 2
    assert row["bur_90d_count"] == 1
    assert row["bur_days_since_update"] == 1
    assert row["bur_maturing_1y_count"] == 1
    assert row["bur_mean_days_saved"] == 30
    assert row["bur_active_cards"] == 1
    assert row["bur_auto_loans"] == 0


def test_debt_ratios_use_matched_balances(bureau):
    row = bureau[1]
    assert row["bur_active_credit"] == 300
    assert row["bur_active_debt"] == 20
    assert row["bur_active_debt_ratio"] == pytest.approx(0.2)
    assert row["bur_missing_debt_share"] == 0.5
    assert bureau[2]["bur_active_debt_ratio"] is None
    assert bureau[3]["bur_overdue_count"] == 1


def test_completed_months_only_and_rated_denominators(bureau):
    row = bureau[1]
    assert row["bur_statement_count"] == 6
    assert row["bur_loans_with_statements"] == 2
    assert row["bur_rated_count"] == 4
    assert row["bur_max_severity"] == 2
    assert row["bur_months_since_late"] == 3
    assert row["bur_3m_late_share"] == 0.5
    assert row["bur_12m_severe_share"] == pytest.approx(1 / 3)
    assert row["bur_12m_late_delta"] == pytest.approx(2 / 3)
    assert row["bur_late_share"] == 0.5


def test_absent_vs_unrated_statements(bureau):
    assert bureau[2]["bur_statement_count"] is None
    assert bureau[3]["bur_statement_count"] == 2
    assert bureau[3]["bur_rated_count"] == 0
    assert bureau[3]["bur_late_share"] is None
    assert bureau[3]["bur_unknown_share"] == 0.5
    assert bureau[3]["bur_closed_month_share"] == 0.5
