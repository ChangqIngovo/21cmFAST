"""Check the density sequence actually delivered to the Fortran driver."""

from dataclasses import replace

import numpy as np
import pytest

from research.pc_evolution.native_history import array_hash
from research.pc_transfer_emulator.photon_accounting import c2ray_inputs as inputs
from research.pc_transfer_emulator.photon_accounting.test_c2ray_matched import _decode


def _history(n):
    z = np.array([20.0, 8.0, 7.0])
    s = np.zeros((len(z), n, n, n))
    s[:, 1, 3, 6] = [1, 2, 0]
    s[:, 7, 5, 4] = [0, 0, 3]
    c = np.ones_like(s)
    c[:, 2, 4, 1] = [1.5, 1.25, 0.5]
    c[:, 1, 3, 6] = [0.5, 0.7501, 1.4998]
    return inputs.History(z, s, c, np.arange(1, 4) / n**3, None)


@pytest.mark.parametrize("n", [16, 24, 32])
def test_endpoint_gas_with_midpoint_dilution(tmp_path, n):
    h = _history(n)
    path = tmp_path / "input.bin"
    m = inputs.prepare(h, path, mode="matched", box_len=256, evolving=True)
    initial, pos, gas, steps = _decode(path)
    assert m["evolving_density"] and m["reference_z"] is None
    assert m["capacity_sha256"] == array_hash(h.capacity)
    assert m["step_count"] == len(steps) == len(h.redshifts)
    assert initial[0] == 20.5 and tuple(initial[-2:]) == (50000.0, 1.0)
    np.testing.assert_array_equal(pos, [[2, 4, 7], [8, 6, 5]])
    atoms = m["mean_native_cell_nuclei"]
    assert m["initial_total_nuclei"] == pytest.approx(n**3 * atoms, rel=1e-14)
    np.testing.assert_allclose(
        gas * (initial[1] / n) ** 3, h.capacity[0] * atoms, rtol=2e-14
    )
    for i, ((dt, mid, box), density, luminosity) in enumerate(steps):
        record = m["steps"][i]
        assert record["endpoint_index"] == i and record["endpoint"]
        assert record["redshift_start"] > mid > record["redshift_end"]
        assert record["redshift_end"] == h.redshifts[i]
        assert mid == record["redshift_density_evaluation"]
        assert box == pytest.approx(initial[1] * 21.5 / (1 + mid), rel=1e-14)
        assert record["total_nuclei"] == pytest.approx(
            h.capacity[i].sum() * atoms, rel=2e-14
        )
        np.testing.assert_allclose(
            density * (box / n) ** 3, h.capacity[i] * atoms, rtol=2e-14
        )
        assert dt * luminosity.sum() == pytest.approx(atoms, rel=2e-14)


def test_repeated_gas_preserves_the_frozen_input_bytes(tmp_path):
    h = _history(24)
    c = h.capacity[1]
    frozen = replace(h, capacity=c, reference_z=8.0)
    repeated = replace(h, capacity=np.broadcast_to(c, h.sources.shape))
    old = inputs.prepare(frozen, tmp_path / "old", mode="matched", box_len=256)
    new = inputs.prepare(
        repeated, tmp_path / "new", mode="matched", box_len=256, evolving=True
    )
    assert old["input_sha256"] == new["input_sha256"]
    assert "evolving_density" not in old and "total_nuclei" not in old["steps"][0]


def test_reject_ambiguous_density_schedules(tmp_path):
    h = _history(16)
    for history, mode, count in (
        (replace(h, capacity=h.capacity[0]), "matched", 1),
        (replace(h, capacity=h.capacity[:-1]), "matched", 1),
        (replace(h, reference_z=8.0), "matched", 1),
        (h, "matched", 2),
        (h, "sfr", 1),
    ):
        with pytest.raises(ValueError):
            inputs.prepare(
                history,
                tmp_path / "bad",
                mode=mode,
                box_len=256,
                evolving=True,
                substeps=count,
            )
    assert not (tmp_path / "bad").exists()
