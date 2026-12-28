import duckdb
import numpy as np
import pytest

from src import cohort_v3
from src.cohort_v2 import collect


def test_staged_reordering_and_missing_history(tmp_path):
    path = tmp_path / "prices.parquet"
    with duckdb.connect() as db:
        db.sql(
            "select * from (values (4,50),(2,70),(8,35)) t(SK_ID_CURR,loan_price)"
        ).write_parquet(str(path))
        cols = collect(
            db,
            path,
            np.array([1, 2, 4]),
            ("loan_",),
            required=False,
            destination=tmp_path,
        )
    assert cols == ["loan_price"]
    np.testing.assert_allclose(
        np.load(tmp_path / "prices.npy").ravel(), [np.nan, 70, 50]
    )


def test_repeated_source_id_fails(tmp_path):
    path = tmp_path / "bad.parquet"
    with duckdb.connect() as db:
        db.sql("select 4 SK_ID_CURR, 15 loan_amount from range(2)").write_parquet(
            str(path)
        )
        with pytest.raises(ValueError, match="Duplicate"):
            collect(
                db,
                path,
                np.array([4]),
                ("loan_",),
                required=False,
                destination=tmp_path,
            )


def test_read_selected_rows_only(monkeypatch, tmp_path):
    monkeypatch.setattr(cohort_v3, "LEGACY", tmp_path)
    monkeypatch.setattr(cohort_v3, "ROOT", tmp_path)
    np.save(tmp_path / "features.npy", np.array([[1], [2], [3]]))
    np.save(tmp_path / "bureau_v3.npy", np.array([[11], [12], [13]]))
    data, names = cohort_v3.load_matrix(
        np.array([2, 0]), {"features": ["a"], "bureau_v3": ["bur_b"]}
    )
    assert names == ["a", "bur_b"]
    np.testing.assert_array_equal(data, [[3, 13], [1, 11]])
