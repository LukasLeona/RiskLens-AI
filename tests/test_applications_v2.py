"""Exercise score coverage, fixed indicators and applicant identity offline."""

import csv
from io import StringIO
from zipfile import ZipFile

import duckdb
import pytest

from src import applications_v2 as app


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app, "fetch", lambda path: "test-digest")
    row = {
        "SK_ID_CURR": 101,
        "TARGET": 0,
        "CODE_GENDER": "M",
        "DAYS_BIRTH": -20000,
        "DAYS_EMPLOYED": 365243,
        "EXT_SOURCE_1": 0.2,
        "EXT_SOURCE_2": 0.5,
        "EXT_SOURCE_3": 0.7,
        "AMT_CREDIT": 800,
        "AMT_GOODS_PRICE": 500,
        "AMT_ANNUITY": 20,
        "AMT_INCOME_TOTAL": 400,
        "CNT_FAM_MEMBERS": 2,
        "CNT_CHILDREN": 1,
        "TOTALAREA_MODE": 0.5,
        "OBS_30_CNT_SOCIAL_CIRCLE": 4,
        "DEF_30_CNT_SOCIAL_CIRCLE": 2,
        "OBS_60_CNT_SOCIAL_CIRCLE": 0,
        "DEF_60_CNT_SOCIAL_CIRCLE": 0,
        **{f"FLAG_DOCUMENT_{i}": int(i == 3) for i in range(2, 22)},
        **{field: "other" for field in app.CATEGORIES},
    }
    row.update(NAME_EDUCATION_TYPE="Higher education", OCCUPATION_TYPE="Drivers")

    def build(*overrides):
        csv_data = StringIO()
        writer = csv.DictWriter(csv_data, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
        for values in overrides:
            writer.writerow(row | values)
        with ZipFile("home.zip", "w") as z:
            z.writestr("raw/application_train.csv", csv_data.getvalue())
        with duckdb.connect(config={"threads": 1}) as db:
            result = db.read_parquet(str(app.build())).order("SK_ID_CURR")
            return [dict(zip(result.columns, values)) for values in result.fetchall()]

    return build


def test_excludes_audit_data_and_preserves_key(snapshot):
    first, changed = snapshot(
        {"SK_ID_CURR": 102, "TARGET": 1, "CODE_GENDER": "F", "DAYS_BIRTH": -11000}
    )
    assert first.pop("SK_ID_CURR") == 101
    assert changed.pop("SK_ID_CURR") == 102
    assert changed == first
    assert all(name.startswith(("app_", "ext_")) for name in first)
    assert first["app_drivers"] == first["app_education_higher"] == 1
    assert first["app_education_secondary"] == 0
    assert first["app_documents"] == first["app_employment_missing"] == 1
    assert first["app_surplus_income"] == 0.75
    assert first["app_social_default_60"] is None
    assert first["ext_product_123"] == pytest.approx(0.07)
    assert first["ext_weighted_123"] == pytest.approx(0.55)


def test_partial_and_missing_data(snapshot):
    _, partial, missing = snapshot(
        {"SK_ID_CURR": 102, "EXT_SOURCE_2": None, "OCCUPATION_TYPE": None},
        {
            "SK_ID_CURR": 103,
            "EXT_SOURCE_1": None,
            "EXT_SOURCE_2": None,
            "EXT_SOURCE_3": None,
            "AMT_GOODS_PRICE": 0,
            "CNT_FAM_MEMBERS": 0,
        },
    )
    assert partial["ext_weighted_123"] == pytest.approx(0.575)
    assert partial["ext_missing"] == partial["app_occupation_missing"] == 1
    assert partial["app_drivers"] == 0
    assert partial["ext_product_123"] is None
    assert missing["ext_missing"] == 3
    assert missing["ext_weighted_123"] is missing["ext_sum"] is None
    assert missing["app_credit_goods"] is missing["app_child_share"] is None


def test_rejects_duplicate_applicants(snapshot):
    with pytest.raises(ValueError, match="unique"):
        snapshot({"SK_ID_CURR": 101})
