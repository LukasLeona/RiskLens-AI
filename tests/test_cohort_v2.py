import numpy as np
import pytest

from src.cohort_v2 import partitions


def test_preserve_legacy_and_seal_new_cohort():
    buckets = np.tile(np.arange(12), 100)
    y = np.repeat([0, 1], 600)
    a = partitions(buckets, y)
    assert len(a["original"]) == 80
    assert len(a["validation"]) == 80
    assert np.all(buckets[a["original"]] % 3 == 0)
    assert np.all(buckets[a["validation"]] % 3 == 0)
    assert set(buckets[a["independent"]]) == {1, 2}
    assert np.array_equal(np.sort(np.concatenate(list(a.values()))), np.arange(len(y)))
    changed = y.copy()
    changed[a["independent"]] = 1
    assert all(np.array_equal(v, partitions(buckets, changed)[k]) for k, v in a.items())


def test_out_of_range_bucket():
    buckets = np.tile(np.arange(12), 100)
    buckets[1] = 13
    with pytest.raises(ValueError, match="partition"):
        partitions(buckets, np.repeat([0, 1], 600))
