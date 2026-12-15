"""Independent source and density ingestion, tested before either RT solver runs."""

import hashlib

import numpy as np
import pytest

from research.pc_transfer_emulator.photon_accounting import (
    c2ray_catalog as catalog,
)
from research.pc_transfer_emulator.photon_accounting import (
    c2ray_inputs as adapter,
)
from research.pc_transfer_emulator.photon_accounting.test_c2ray_matched import _decode


def test_asymmetric_block_sums_and_seams():
    data = np.zeros((128,) * 3, dtype=np.float32)
    data[7, 79, 120] = 1.0
    data[0, 72, 127] = 2.0
    data[8, 79, 120] = 4.0
    data[127, 1, 15] = 8.0
    reduced = catalog._block_sums(data)
    assert reduced.sum() == 15
    assert reduced[0, 9, 15] == 3
    assert reduced[1, 9, 15] == 4
    assert reduced[15, 0, 1] == 8


def _fixture(root, monkeypatch, epochs, rows):
    """Synthetic maps with the real archived global targets and shifting sources."""
    monkeypatch.setattr(catalog, "NATIVE", 32)
    coevals = {}
    for j, z in enumerate(epochs):
        target = float(rows[z, "original_flat"]["mean_source"])
        c = np.ones((32,) * 3)
        c[1, 3, 31] = 2.0 + j
        c[11, 9, 0] = 0.4
        for i, arm in enumerate(catalog.ARMS):
            folder = root / "native" / f"fid_{arm}" / "seed107031" / f"z{z:g}"
            folder.mkdir(parents=True)
            s = np.zeros_like(c, dtype="<f4")
            s[0, 8 + 2 * i, 31] = 0.25 * target * c.size
            s[30, 2 * (j % 2), 11] = 0.75 * target * c.size
            path = folder / "native.npz"
            # No ES x field, prior pilot files or source conversions.
            np.savez_compressed(path, s=s, c=c)
            rows[z, "matched_" + arm] = {
                "native_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source_sha256": hashlib.sha256(s).hexdigest(),
                "mean_source": float(s.mean(dtype=np.float64)),
            }
            coevals[arm, z] = s, c
    monkeypatch.setattr(catalog, "_audit", lambda: (epochs, rows))
    return coevals


def test_full_matched_history(tmp_path, monkeypatch):
    epochs, rows = catalog._audit()
    assert len(epochs) == 48
    raw = tmp_path / "raw"
    coevals = _fixture(raw, monkeypatch, epochs, rows)
    out = tmp_path / "catalogs"
    config = catalog.generate(raw, out)
    with pytest.raises(FileExistsError):
        catalog.generate(raw, out)
    targets = np.array([float(rows[z, "original_flat"]["mean_source"]) for z in epochs])
    for i, arm in enumerate(catalog.ARMS):
        # Compare physical quantities to the production adapter only here.
        h = adapter.History(
            np.array(epochs),
            np.stack([adapter._reduce(coevals[arm, z][0], 16) for z in epochs]),
            adapter._reduce(coevals[arm, 8][1], 16),
            targets,
            8.0,
        )
        binary = tmp_path / f"{arm}.bin"
        manifest = adapter.prepare(h, binary, mode="matched", box_len=256)
        assert config == {k: manifest[k] for k in config}
        initial, positions, initial_gas, steps = _decode(binary)
        folder = out / arm
        with (folder / "history.dat").open() as f:
            assert f.readline().split() == ["16", "48", "3"]
            np.testing.assert_array_equal(
                np.fromstring(f.readline(), sep=" "), initial[:6]
            )
            clock = np.loadtxt(f)
        np.testing.assert_array_equal(clock[:, 3], epochs)
        np.testing.assert_array_equal(
            positions, [[1, 5 + i, 16], [16, 1, 6], [16, 2, 6]]
        )
        atoms = manifest["mean_native_cell_nuclei"]
        cumulative = 0.0
        for j in range(49):
            gas = np.loadtxt(folder / f"gas{j:03d}.dat")
            assert gas.shape == (4096, 4)
            xyz = tuple(gas[:, :3].astype(int).T - 1)
            assert len(np.unique(np.ravel_multi_index(xyz, (16,) * 3))) == 4096
            expected = initial_gas if j == 0 else steps[j - 1][1]
            np.testing.assert_allclose(gas[:, 3], expected[xyz], rtol=2e-12, atol=0)
            if j:
                values, _, q = steps[j - 1]
                np.testing.assert_allclose(clock[j - 1, :3], values, rtol=2e-12, atol=0)
                with (folder / f"s{j:03d}/test_sources.dat").open() as f:
                    assert int(f.readline()) == 3
                    sources = np.loadtxt(f)
                np.testing.assert_array_equal(sources[:, :3], positions)
                np.testing.assert_allclose(sources[:, 3], q, rtol=2e-12, atol=0)
                cumulative += sources[:, 3].sum() * clock[j - 1, 0]
                assert cumulative / (atoms * 16**3) == pytest.approx(
                    targets[j - 1], rel=2e-13, abs=0
                )


@pytest.mark.parametrize("corrupt", ["source", "archive", "budget"])
def test_reject_drift(tmp_path, monkeypatch, corrupt):
    _, rows = catalog._audit()
    _fixture(tmp_path, monkeypatch, [20.0, 8.0], rows)
    row = rows[20, "matched_falling"]
    if corrupt == "budget":
        rows[20, "original_flat"]["mean_source"] = 0
    elif corrupt == "source":
        row["source_sha256"] = "wrong"
    else:
        row["native_sha256"] = "wrong"
    with pytest.raises(ValueError, match="inventory|archive|budget"):
        catalog.generate(tmp_path, tmp_path / "results")
