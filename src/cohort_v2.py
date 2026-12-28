"""Reconstruct the original split exactly and reserve a disjoint audit cohort."""

import functools
import json
import operator
from pathlib import Path

import duckdb
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path("artifacts/v2")
BASE = Path("artifacts/features.parquet")
DROP = {"SK_ID_CURR", "TARGET", "CODE_GENDER", "age_band", "DAYS_BIRTH"}


def partitions(buckets, y):
    # The original sample was hash(id) % 3 == 0, ordered by id.
    old = np.flatnonzero(buckets % 3 == 0)
    fit, test = train_test_split(old, test_size=0.2, random_state=42, stratify=y[old])
    fit, val = train_test_split(fit, test_size=0.25, random_state=42, stratify=y[fit])
    audit = np.flatnonzero(np.isin(buckets, [1, 2]))
    additional = np.flatnonzero(np.isin(buckets, [4, 5, 7, 8, 10, 11]))
    parts = {
        "fit": np.sort(np.concatenate([fit, additional])),
        "validation": val,
        "original": test,
        "independent": audit,
    }
    if not np.array_equal(
        np.sort(np.concatenate(list(parts.values()))), np.arange(len(y))
    ):
        raise ValueError("Incomplete or overlapping partitions")
    return parts


def collect(con, path, ids, prefix, *, required, destination=None):
    """Scatter numeric batches into sorted applicant order without a wide join."""
    cols = [c for c in con.read_parquet(str(path)).columns if c not in DROP]
    if not cols or not all(c.startswith(prefix) for c in cols):
        raise ValueError(f"Unexpected schema in {path}")
    target = (destination or ROOT) / (path.stem + ".npy")
    a = np.lib.format.open_memmap(
        target, mode="w+", shape=(len(ids), len(cols)), dtype="float32"
    )
    if not required:
        a[:] = np.nan
    found = np.zeros(len(ids), dtype=bool)
    q = con.execute(
        "select SK_ID_CURR," + ",".join(cols) + " from read_parquet(?)", [str(path)]
    )
    while len(block := q.fetch_df_chunk(4)):
        keys = block.pop("SK_ID_CURR").to_numpy()
        idx = np.searchsorted(ids, keys)
        keep = (idx < len(ids)) & (ids[idx.clip(max=len(ids) - 1)] == keys)
        dest = idx[keep]
        if found[dest].any() or len(np.unique(dest)) != len(dest):
            raise ValueError(f"Duplicate applicant in {path}")
        found[dest] = True
        values = block.to_numpy(dtype="float32", na_value=np.nan)[keep]
        if np.isinf(values).any():
            raise ValueError(f"Infinite features in {path}")
        a[dest] = values
    if required and not found.all():
        raise ValueError(f"Missing applicant in {path}")
    a.flush()
    return cols


def prepare(base_only=False):
    ROOT.mkdir(exist_ok=True, parents=True)
    # A rebuild can partially overwrite arrays. Invalidate dependent manifests first.
    for path in (
        ROOT / "columns.json",
        ROOT.parent / "v3/blocks.json",
        ROOT.parent / "v3/columns.json",
    ):
        path.unlink(missing_ok=True)
    with duckdb.connect(config={"threads": 1, "memory_limit": "550MB"}) as db:
        meta = db.execute(
            """select SK_ID_CURR,TARGET,hash(SK_ID_CURR)%12 bucket,
              CODE_GENDER,age_band from read_parquet(?) order by SK_ID_CURR""",
            [str(BASE)],
        ).df()
        ids = meta.SK_ID_CURR.to_numpy()
        y = meta.TARGET.to_numpy()
        expected = json.loads(Path("reports/source.json").read_text())["rows"][
            "application_train"
        ]
        if len(ids) != expected or not meta.SK_ID_CURR.is_unique or set(y) != {0, 1}:
            raise ValueError("Invalid applicant grain or labels")
        splits = partitions(meta.bucket.to_numpy(), y)
        print({k: len(v) for k, v in splits.items()}, flush=True)
        np.savez(
            ROOT / "split.npz",
            y=y,
            gender=meta.CODE_GENDER.to_numpy(dtype=str),
            age=meta.age_band.to_numpy(),
            **splits,
        )
        features = {BASE.stem: collect(db, BASE, ids, ("",), required=True)}
        if not base_only:
            for file, prefix in [
                ("applications_v2", ("app_", "ext_")),
                ("history_v2", ("h2_", "h3_")),
            ]:
                features[file] = collect(
                    db,
                    Path("artifacts") / (file + ".parquet"),
                    ids,
                    prefix,
                    required=file == "applications_v2",
                )
        names = functools.reduce(operator.iadd, features.values(), [])
        if len(set(names)) != len(names) or DROP.intersection(names):
            raise ValueError("Overlapping or forbidden feature names")
        (ROOT / "columns.json").write_text(json.dumps(features))
        print(len(names), "features", flush=True)


if __name__ == "__main__":
    prepare()
