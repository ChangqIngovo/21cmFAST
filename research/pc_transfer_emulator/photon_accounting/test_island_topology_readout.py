"""Exercise the optional topology calibration without a transport dependency."""

import json

import numpy as np
import pytest

from . import island_distilled_emulator as parent
from . import island_topology_readout as topology


def _parent():
    return parent.package_model({"training_seeds": [1]}, {"training_seeds": [2]})


def test_rejects_calibration_seed_seen_by_either_parent_head():
    model = _parent()
    for seed in (1, 2):
        with pytest.raises(ValueError, match="used to fit the parent"):
            topology.fit(model, [{"seed": seed}])


def test_conserves_inventory_and_is_equivariant_under_periodic_translations():
    from research.pc_analytic_emulator.late_candidate import local_bound

    rng = np.random.default_rng(225)
    c = np.exp(rng.normal(0, 0.2, (4, 4, 4)))
    s = c * rng.uniform(0, 0.7, c.shape)
    upper = local_bound(s, c, 6.5, 8)
    fraction = rng.uniform(0.1, 0.95, c.shape)
    prior, truth = upper * fraction, upper * (0.1 + 0.8 * fraction)
    head = topology._fit_coefficients([(s, c, prior, truth, 6.5, 8)])
    result = topology.correct(head, s, c, prior, redshift=6.5, box_len=8)
    shift = lambda a: np.roll(a, (1, -2, 2), axis=(0, 1, 2))
    moved = topology.correct(
        head, shift(s), shift(c), shift(prior), redshift=6.5, box_len=8
    )
    np.testing.assert_allclose(moved, shift(result), rtol=0, atol=3.0e-6)
    assert np.average(result, weights=c) == pytest.approx(
        np.average(prior, weights=c), abs=1.0e-12
    )
    assert np.all((result >= 0) & (result <= upper))
    assert np.max(abs(result - prior)) > 1.0e-4


def test_source_free_forecast_needs_only_one_checkpoint_and_a_native_npz(tmp_path):
    fitted = topology.package_model(_parent(), {"schema": "topology-readout-v1"}, [3])
    weights = tmp_path / "weights.json"
    topology.save(weights, fitted)
    native, result = tmp_path / "grids.npz", tmp_path / "forecast.npz"
    c = np.ones((4, 4, 4))
    np.savez(native, source=np.zeros_like(c), capacity=c)
    topology.main(
        [
            "predict",
            "--model",
            str(weights),
            "--input",
            str(native),
            "--output",
            str(result),
            "--redshift",
            "6.5",
            "--box-len",
            "8",
        ]
    )
    with np.load(result, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["xHI"], c)
        assert json.loads(str(f["diagnostics"]))["relative_photon_residual"] == 0
    modified = json.loads(weights.read_text())
    modified["head"]["schema"] = "other"
    weights.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="checksum"):
        topology.load(weights)
