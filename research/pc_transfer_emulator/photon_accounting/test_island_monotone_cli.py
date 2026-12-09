"""Verify offline native sweep products, bounded batching and signed restart."""

import json

import numpy as np
import pytest

from . import island_monotone_cli as cli
from .final_teacher_check import _checksum, _digest


@pytest.mark.parametrize("keys", [("s", "c"), ("source", "capacity")])
def test_signed_sweep_writes_native_cubes_and_resumes(tmp_path, monkeypatch, keys):
    """All conditions have signed cubes; repeated calls verify results without transport."""
    rng = np.random.default_rng(3901)
    c = rng.uniform(0.7, 1.2, size=(3, 3, 3))
    s = rng.uniform(0, 0.4, size=c.shape)
    native = tmp_path / "inputs.npz"
    np.savez(native, **{keys[0]: s, keys[1]: c})
    root = tmp_path / "result"
    opts = [
        "--input",
        str(native),
        "--output",
        str(root),
        "--redshift",
        "6.5",
        "--box-len",
        "6",
        "--directions",
        "96",
        "--periods",
        "2",
        "4",
        "--scales",
        "0",
        "0.999",
        "1",
        "--batch-size",
        "2",
        "--checkpoint-dir",
        str(tmp_path / "state"),
    ]
    cli.main(opts)
    request = json.loads((root / "request.json").read_text())
    signature = request.pop("sha256")
    assert signature == _checksum(request)
    assert request["native_keys"] == list(keys)
    receipt = cli._load(root / "result.json")
    assert receipt["request_sha256"] == signature
    assert len(receipt["forecasts"]) == 6
    assert len(list((tmp_path / "state" / signature).glob("*.npz"))) == 4
    for row in receipt["forecasts"]:
        with np.load(root / row["file"], allow_pickle=False) as data:
            cube = data["xHI"]
        assert cube.shape == c.shape
        assert _digest(cube) == row["xHI_sha256"]
        if row["source_multiplier"] == 0:
            np.testing.assert_array_equal(cube, 1)
        assert row["relative_photon_residual"] < 1e-12

    def reject(*args, **kwargs):
        pytest.fail("repeated complete request must verify the existing result")

    monkeypatch.setattr(cli.model, "predict_scales", reject)
    cli.main(opts)
    other = list(opts)
    other[other.index("6.5")] = "6.4"
    with pytest.raises(ValueError, match="different forecast"):
        cli.main(other)
    (root / receipt["forecasts"][0]["file"]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum failed"):
        cli.main(opts)
