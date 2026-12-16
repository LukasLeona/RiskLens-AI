"""Run the real six-table feature build on synthetic, offline inputs."""

import json
from zipfile import ZipFile

import pytest

APPLICANTS = (
    "SK_ID_CURR,TARGET,CODE_GENDER,DAYS_BIRTH,DAYS_EMPLOYED,AMT_CREDIT,"
    "AMT_INCOME_TOTAL,AMT_ANNUITY,EXT_SOURCE_1,EXT_SOURCE_2,EXT_SOURCE_3\n"
    "101,1,F,-13000,365243,600,200,30,0.3,,0.7\n"
    "102,0,M,-16000,-800,900,0,0,0.1,0.2,0.3\n"
)
HISTORIES = {
    "bureau": (
        "SK_ID_CURR,DAYS_CREDIT,CREDIT_DAY_OVERDUE,AMT_CREDIT_SUM,"
        "AMT_CREDIT_SUM_DEBT,CNT_CREDIT_PROLONG\n"
        "101,-90,4,100,50,0\n101,-70,0,300,10,1\n999,-10,0,800,500,0\n"
    ),
    "previous_application": (
        "SK_ID_CURR,AMT_APPLICATION,AMT_CREDIT,AMT_ANNUITY,DAYS_DECISION,"
        "CNT_PAYMENT,NAME_CONTRACT_STATUS\n"
        "101,300,300,30,-120,10,Approved\n101,500,0,0,-90,12,Refused\n"
    ),
    "installments_payments": (
        "SK_ID_CURR,DAYS_INSTALMENT,AMT_INSTALMENT,AMT_PAYMENT,DAYS_ENTRY_PAYMENT\n"
        "101,-60,100,100,-60\n101,-30,100,50,-25\n"
    ),
    "POS_CASH_balance": (
        "SK_ID_CURR,SK_DPD,SK_DPD_DEF,MONTHS_BALANCE,CNT_INSTALMENT_FUTURE\n"
        "101,6,1,-4,10\n101,3,0,-3,9\n"
    ),
    "credit_card_balance": (
        "SK_ID_CURR,AMT_BALANCE,AMT_CREDIT_LIMIT_ACTUAL,AMT_DRAWINGS_CURRENT,SK_DPD\n"
        "101,200,900,40,1\n101,300,900,75,0\n"
    ),
}


@pytest.fixture
def build_archive(monkeypatch, tmp_path):
    from src import features

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(features, "fetch", lambda path: "test-digest")

    def build(applicants=APPLICANTS):
        archive = tmp_path / "fixture.zip"
        with ZipFile(archive, "w") as z:
            z.writestr("data/application_train.csv", applicants)
            for name, rows in HISTORIES.items():
                z.writestr(f"data/{name}.csv", rows)
        features.build(archive)

    return build


def test_aggregate_before_join(build_archive, tmp_path):
    build_archive()
    import duckdb

    # The orphan bureau ID must disappear, while 102 must survive all five joins.
    with duckdb.connect() as db:
        rows = db.execute(
            """
            select SK_ID_CURR, DAYS_EMPLOYED, credit_income, term_proxy, external_mean,
                   h1_count, debt_share, refusal_share, late_share, paid_ratio,
                   h4_SK_DPD_max, h5_AMT_BALANCE_avg
            from 'artifacts/features.parquet' order by SK_ID_CURR
            """
        ).fetchall()
    assert len(rows) == 2
    assert rows[0] == (101, None, 3, 20, 0.5, 2, 0.15, 0.5, 0.5, 0.75, 6, 250)
    assert rows[1][:4] == (102, -800, None, None)
    assert all(value is None for value in rows[1][5:])
    source = json.loads((tmp_path / "reports/source.json").read_text())
    assert source["sha256"] == "test-digest"
    assert source["rows"]["application_train"] == 2
    assert source["rows"]["bureau"] == 3


@pytest.mark.parametrize("replacement", ["101,0", "102,2"])
def test_reject_duplicate_id_or_invalid_label(build_archive, tmp_path, replacement):
    with pytest.raises(ValueError):
        build_archive(APPLICANTS.replace("102,0", replacement))
    assert not (tmp_path / "artifacts/features.parquet").exists()
    assert not (tmp_path / "reports/source.json").exists()


def test_failed_rebuild_keeps_last_good_outputs(build_archive, tmp_path):
    build_archive()
    paths = [tmp_path / "artifacts/features.parquet", tmp_path / "reports/source.json"]
    originals = [path.read_bytes() for path in paths]
    with pytest.raises(ValueError):
        build_archive(APPLICANTS.replace("102,0", "101,0"))
    assert [path.read_bytes() for path in paths] == originals
    assert list((tmp_path / "artifacts").iterdir()) == [paths[0]]
