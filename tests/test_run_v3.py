import pytest

from src import cohort_v3
from src.run_v3 import plan


def test_order_and_archive_propagation():
    steps = list(plan("my data.zip", True))
    assert steps[-1] == ("evaluate_v3",)
    assert steps.index(("evaluate_v2",)) < steps.index(("select_v3",))
    assert steps[-4:] == [
        ("boost_v3", "history"),
        ("boost_v3", "compact"),
        ("select_v3",),
        ("evaluate_v3",),
    ]
    assert sum("my data.zip" in row for row in steps) == 6
    assert (
        list(plan("my data.zip")) == steps[steps.index(("bureau_v3", "my data.zip")) :]
    )


def test_interrupted_refresh_disables_training_but_preserves_bundle(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(cohort_v3, "ROOT", tmp_path)
    monkeypatch.setattr(cohort_v3, "LEGACY", tmp_path / "missing")
    for file in ("columns.json", "blocks.json", "model.joblib"):
        (tmp_path / file).write_text("old")
    with pytest.raises(FileNotFoundError):
        cohort_v3.prepare()
    assert (tmp_path / "model.joblib").read_text() == "old"
    assert not list(tmp_path.glob("*.json"))


def test_preview_without_data(tmp_path, monkeypatch, capsys):
    from src import run_v3

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_v3.sys, "argv", ["runner", "data set.zip", "--dry-run"])
    monkeypatch.setattr(
        run_v3.subprocess, "run", lambda *a, **kw: pytest.fail("started process")
    )
    run_v3.main()
    assert capsys.readouterr().out.splitlines() == [
        "src." + " ".join(step) for step in plan("data set.zip")
    ]
    assert not list(tmp_path.iterdir())


def test_partial_baseline_lists_missing_files(tmp_path, monkeypatch, capsys):
    from src import run_v3

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_v3.sys, "argv", ["runner"])
    model = tmp_path / "artifacts/v2/model.joblib"
    model.parent.mkdir(parents=True)
    model.touch()
    with pytest.raises(SystemExit) as stopped:
        run_v3.main()
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert "split.npz" in err and "features.parquet" in err
    assert "model.joblib" not in err
