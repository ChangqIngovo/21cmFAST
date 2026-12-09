"""Regression tests for the explicitly invoked finite-pulse diagnostic."""

import numpy as np
import pytest

from . import island_sparse_pulse_audit as audit


def test_empty_and_fully_absorbed_emission():
    """Below capacity a homogeneous, optically thick pulse remains in its donor."""
    c = np.ones((4,) * 3)
    for yield_ in (0.0, 0.25):
        result = audit.predict(
            yield_ * c, c, redshift=20, box_len=8.0, periods=2, directions=96
        )
        np.testing.assert_allclose(result["xHI"], 1 - yield_, atol=1e-14)
        np.testing.assert_array_equal(result["unabsorbed_per_H"], np.zeros(32))
        assert result["relative_photon_residual"].max() < 1.0e-13


def test_truncation_and_boundary_counts_close_without_field_derived_escape():
    """Exercise a positive tail, periodic translation invariance and memory errors."""
    c = np.ones((4,) * 3)
    s = np.zeros_like(c)
    s[0, 0, 0] = 100.0
    kwargs = {"redshift": 6.5, "box_len": 8, "periods": 4, "directions": 96, "doses": 8}
    x = audit.predict(s, c, **kwargs)
    y = audit.predict(np.roll(s, 1, axis=2), c, **kwargs)
    assert x["escaped_per_H"][-1] > 0.0
    assert np.all(np.diff(x["escaped_per_H"]) >= 0.0)
    assert np.all(np.diff(x["pending_per_H"]) >= 0.0)
    assert x["relative_photon_residual"].max() < 1e-10
    assert x["xHI"].mean() + s.mean() - 1 == pytest.approx(
        x["unabsorbed_per_H"][-1], abs=5e-13
    )
    np.testing.assert_allclose(np.roll(x["xHI"], 1, axis=2), y["xHI"], atol=1e-12)
    with pytest.raises(MemoryError, match="memory"):
        audit.predict(s, c, memory_mib=1, **kwargs)


def test_interrupted_audit_restarts_with_the_same_frontier_inventories(
    tmp_path, monkeypatch
):
    """An asynchronous stop between doses preserves both fluxes and the neutral field."""
    rng = np.random.default_rng(295)
    c = rng.uniform(0.8, 1.2, (5,) * 3)
    s = 2.3 * rng.poisson(0.55, c.shape)
    params = {
        "redshift": 6.5,
        "box_len": 10.0,
        "periods": 2,
        "directions": 96,
        "doses": 7,
    }
    original = audit.predict(s, c, **params)
    path = tmp_path / "dose.npz"
    kernel = audit._advance

    def stop(*args):
        if args[3] == 3:
            raise RuntimeError("interrupted")
        return kernel(*args)

    monkeypatch.setattr(audit, "_advance", stop)
    with pytest.raises(RuntimeError, match="interrupted"):
        audit.predict(s, c, **params, checkpoint=path)
    with np.load(path, allow_pickle=False) as cp:
        assert audit.json.loads(str(cp["state"]))["completed"] == 3
    monkeypatch.setattr(audit, "_advance", kernel)
    with pytest.raises(ValueError, match="Changed inputs"):
        audit.predict(s * 1.05, c, **params, checkpoint=path)
    final = audit.predict(s, c, **params, checkpoint=path)
    for k in ("xHI", "pending_per_H", "escaped_per_H", "relative_photon_residual"):
        np.testing.assert_array_equal(final[k], original[k])
    with np.load(path, allow_pickle=False) as saved:
        payload = {k: saved[k] for k in saved.files}
    payload["neutral"].flat[0] += 1e-4
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="damaged sparse pulse"):
        audit.predict(s, c, **params, checkpoint=path)


def test_active_packet_limit_does_not_publish_a_partial_dose(tmp_path):
    """A dense pulse exhausts the dynamic packet budget after geometry fits in memory."""
    c = np.ones((8,) * 3)
    checkpoint = tmp_path / "pending.npz"
    with pytest.raises(MemoryError, match="active-packet"):
        audit.predict(
            2 * c,
            c,
            box_len=16.0,
            redshift=6.5,
            periods=2,
            directions=1536,
            doses=1,
            memory_mib=6,
            checkpoint=checkpoint,
        )
    assert not checkpoint.exists()
