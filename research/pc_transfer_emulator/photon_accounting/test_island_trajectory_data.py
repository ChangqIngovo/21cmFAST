"""Validate offline trajectory acquisition and independent photon ledgers."""

from pathlib import Path

import numpy as np
import pytest

from . import island_sparse_pulse_audit as sparse
from . import island_trajectory_data as data
from . import island_v3_gadi_data as gadi


def test_sparse_trajectory_matches_unsplit_run(tmp_path: Path) -> None:
    """Sampling states must not change the terminal transport result or any flux."""
    rng = np.random.default_rng(39071)
    c = rng.uniform(0.8, 1.2, size=(4, 4, 4))
    s = rng.uniform(0.0, 0.3, size=c.shape)
    s[1, 2, 3] += c.sum() * 0.75
    inputs = tmp_path / "native.npz"
    output = tmp_path / "trajectory.npz"
    np.savez(inputs, s=s, c=c)
    data.main(
        [
            "sparse",
            "--input",
            str(inputs),
            "--output",
            str(output),
            "--seed",
            "134",
            "--arm",
            "pilot",
            "--redshift",
            "6.5",
            "--box-len",
            "8",
            "--periods",
            "3",
            "--directions",
            "96",
        ]
    )
    ref = sparse.predict(s, c, box_len=8.0, redshift=6.5, directions=96, periods=3)
    with np.load(output, allow_pickle=False) as saved:
        stages, field, budget = (
            saved["stages"],
            saved["xhi_stages"],
            saved["unabsorbed_per_H"],
        )
        np.testing.assert_array_equal(stages, data.STAGES)
        np.testing.assert_array_equal(field[0], np.ones_like(c))
        assert int(saved["seed"]) == 134
        np.testing.assert_array_equal(field[-1], ref["xHI"])
        np.testing.assert_array_equal(
            budget[1:], ref["unabsorbed_per_H"][stages[1:] - 1]
        )
        assert np.max(np.diff(field, axis=0)) <= 2e-14
        for step, xhi, left in zip(stages, field, budget, strict=True):
            np.testing.assert_allclose(
                ((1 - xhi) * c).sum() / c.sum() + left,
                s.sum() / c.sum() * step / 32,
                atol=2e-12,
                rtol=0,
            )


def test_gadi_training_trajectory_sparse_prefixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve the actual saved native exposures and keep test-seed labels inaccessible."""
    c = np.ones((4, 4, 4))
    s = 0.5 * c
    sample = {"s": s, "c": c}
    monkeypatch.setattr(gadi, "inputs", lambda *args: (sample, "native", "IC"))
    monkeypatch.setattr(gadi, "reference", lambda *args: (c * 0.5, 0.0))
    monkeypatch.setattr(
        gadi, "training_prefixes", lambda *args, **kwargs: [(24, c * 0.625, 0.0)]
    )
    row = data.gadi_training_trajectory(
        tmp_path, tmp_path, gadi.SPLITS["train"][0], gadi.ARMS[0]
    )
    np.testing.assert_equal(row["stages"], [0, 24, 32])
    np.testing.assert_equal(row["xhi_stages"][-1], c * 0.5)
    assert row["fidelity"] == "native_finite_pulse"
    with pytest.raises(ValueError, match="registered training"):
        data.gadi_training_trajectory(tmp_path, tmp_path, 123721019, gadi.ARMS[0])


def test_manifest_authenticates_stages_and_split(tmp_path: Path) -> None:
    """Reject an unauthorized seed, changed record or independently inconsistent photon ledger."""
    import hashlib

    from research.pc_transfer_emulator.validated.run import archive

    c = np.ones((3, 3, 3))
    row = {
        "seed": 15,
        "arm": "dense",
        "s": 0.5 * c,
        "c": c,
        "stages": np.array([0, 16, 32]),
        "xhi_stages": np.stack([c, c * 0.75, c * 0.5]),
        "unabsorbed_per_H": np.zeros(3),
        "doses": 32,
        "redshift": 6.5,
        "box_len": 6.0,
        "periods": 8,
        "directions": 1536,
        "fidelity": "native_finite_pulse",
    }
    record = tmp_path / "records" / "case.npz"
    archive(record, **row)
    manifest = data.build_manifest(tmp_path)
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert (
        len(
            list(data.iter_training(manifest, training_seeds=[15], expected_sha256=sha))
        )
        == 1
    )
    with pytest.raises(ValueError, match="training split"):
        list(data.iter_training(manifest, training_seeds=[16]))
    row["xhi_stages"][1, 0, 0, 0] *= 0.9
    archive(record, **row)
    with pytest.raises(ValueError, match="checksum"):
        list(data.iter_training(manifest, training_seeds=[15]))
    with pytest.raises(ValueError, match="Photon inventory"):
        data.read_trajectory(record)


def test_native_trajectory_checkpoint_replay(tmp_path: Path) -> None:
    """A genuine positive-emission shot and its restarted exposure sequence must match exactly."""
    c = np.ones((4, 4, 4))
    s = np.zeros_like(c)
    s[1, 1, 1] = 1.5
    options = {
        "redshift": 6.5,
        "box_len": 8.0,
        "work": tmp_path,
        "directions": 96,
        "periods": 2,
    }
    first = data.native_trajectory(s, c, **options)
    repeat = data.native_trajectory(s, c, **options)
    np.testing.assert_array_equal(first["xhi_stages"], repeat["xhi_stages"])
    np.testing.assert_array_equal(first["unabsorbed_per_H"], repeat["unabsorbed_per_H"])
    assert first["xhi_stages"][-1].min() < first["xhi_stages"][0].min()
    with pytest.raises(ValueError, match="stale"):
        data.native_trajectory(0.9 * s, c, **options)
