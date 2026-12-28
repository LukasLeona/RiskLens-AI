"""Keep the original rows and split boundaries while adding history blocks."""

import json
from pathlib import Path

import duckdb
import numpy as np

from src.cohort_v2 import BASE, DROP, collect, partitions
from src.cohort_v2 import ROOT as LEGACY

ROOT = Path("artifacts/v3")
BLOCKS = {
    "bureau_v3": ("bur_",),
    "cards_v3": ("card_", "pos_"),
    "contracts_v3": ("loan_",),
}


def read_split():
    with np.load(LEGACY / "split.npz") as f:
        return {key: f[key] for key in f.files}


def verified_ids(db, split):
    frame = db.execute(
        "select SK_ID_CURR,TARGET,hash(SK_ID_CURR)%12 bucket from read_parquet(?) order by SK_ID_CURR",
        [str(BASE)],
    ).fetchnumpy()
    ids = frame["SK_ID_CURR"]
    if (np.diff(ids) <= 0).any() or not np.array_equal(frame["TARGET"], split["y"]):
        raise ValueError("Rebuild v2 matrices in sorted applicant order")
    expected = partitions(frame["bucket"], split["y"])
    for key, idx in expected.items():
        if not np.array_equal(idx, split[key]):
            raise ValueError(f"Split mismatch in {key}")
    return ids


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    # Leave the served bundle intact. A failed feature refresh must block fitting.
    for manifest in ("columns.json", "blocks.json"):
        (ROOT / manifest).unlink(missing_ok=True)
    ordered = json.loads((LEGACY / "columns.json").read_text())
    with duckdb.connect(config={"threads": 1, "memory_limit": "350MB"}) as db:
        ids = verified_ids(db, read_split())
        for stem, prefix in BLOCKS.items():
            ordered[stem] = collect(
                db,
                Path("artifacts") / (stem + ".parquet"),
                ids,
                prefix,
                required=False,
                destination=ROOT,
            )
    names = [col for names in ordered.values() for col in names]
    if len(names) != len(set(names)) or DROP.intersection(names):
        raise ValueError("Duplicate or reserved column")
    temp = ROOT / "blocks.part"
    temp.write_text(json.dumps(ordered))
    temp.replace(ROOT / "blocks.json")
    print("Aligned", len(ids), "rows and", len(names), "features")


def iter_blocks(schema):
    for stem, cols in schema.items():
        folder = ROOT if stem in BLOCKS or stem.startswith("derived_") else LEGACY
        block = np.load(folder / (stem + ".npy"), mmap_mode="r")
        if block.shape[1] != len(cols):
            raise ValueError(f"Column count mismatch in {stem}")
        yield block, cols


def load_matrix(rows, schema):
    """Read just the requested rows. Never assemble a full dataset copy."""
    names = [name for cols in schema.values() for name in cols]
    data = np.empty((len(rows), len(names)), dtype=np.float32)
    offset = 0
    for block, cols in iter_blocks(schema):
        for start in range(0, len(rows), 4096):
            take = rows[start : start + 4096]
            data[start : start + len(take), offset : offset + len(cols)] = block[take]
        offset += len(cols)
    return data, names


if __name__ == "__main__":
    prepare()
