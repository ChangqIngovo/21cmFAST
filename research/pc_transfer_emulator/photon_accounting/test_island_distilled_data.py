import json

import numpy as np
import pytest

from . import island_distilled_data as data


def test_manifest_preserves_fidelity_and_detects_changed_record(tmp_path):
    c = np.ones((2, 2, 2))
    s = 0.25 * c
    field = 0.75 * c
    path = data.store(
        tmp_path,
        s,
        c,
        field,
        0.0,
        seed=27,
        arm="dense",
        redshift=6.5,
        box_len=4.0,
        periods=8,
        directions=384,
        doses=32,
        fidelity="native",
    )
    manifest = data.build_manifest(tmp_path)
    (record,) = data.iter_training(manifest)
    assert record["fidelity"] == "native"
    np.testing.assert_array_equal(record["xhi"], field)
    with path.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="Changed training record"):
        list(data.iter_training(manifest))


def test_manifest_rejects_duplicate_field(tmp_path):
    c = np.ones((2, 2, 2))
    data.store(
        tmp_path,
        0 * c,
        c,
        c,
        0.0,
        seed=28,
        arm="test",
        redshift=6.5,
        box_len=4.0,
        periods=8,
        directions=384,
        doses=32,
        fidelity="native",
    )
    manifest = data.build_manifest(tmp_path)
    index = json.loads(manifest.read_text())
    index["records"] *= 2
    index["records_sha256"] = data._table_sha(index["records"])
    manifest.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="Duplicate"):
        list(data.iter_training(manifest))
