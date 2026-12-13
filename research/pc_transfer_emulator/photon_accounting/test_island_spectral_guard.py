"""Test spectral mixing against independently measured shell powers."""

import numpy as np
import pytest

from research.pc_field_emulator.evaluation import shell_spectra

from .island_spectral_guard import guard


def test_phase_reversal() -> None:
    """Find the far feasible interval beyond a zero of the mixed spectrum."""
    spike = np.zeros((8,) * 3)
    spike[0, 0, 0] = 0.125
    spike -= spike.mean()
    anchor = 0.5 + spike
    density = np.ones_like(anchor)
    _, stats = guard(anchor, 0.5 - 2 * spike, density, 16)
    assert stats["step"] == pytest.approx((1 + np.sqrt(1.015)) / 3, abs=1e-12)
    _, stats = guard(anchor, 0.5 - spike, density, 16)
    assert stats["step"] == 1


@pytest.mark.parametrize("n", [7, 8])
def test_power_and_projection(n: int) -> None:
    """Verify real FFT weights, mass and cellwise bounds for odd and even boxes."""
    rng = np.random.default_rng(n)
    density = rng.uniform(0.5, 1.5, (n,) * 3)
    anchor, candidate = rng.uniform(0.2, 0.8, (2, *density.shape))
    candidate += np.average(anchor - candidate, weights=density)
    result, stats = guard(anchor, candidate, density, 16, tolerance=0.02)
    spectra = shell_spectra({"teacher": anchor * density, "mix": result * density}, 16)
    change = np.abs(np.array(spectra["P_mix"]) / spectra["P_teacher"] - 1)
    assert np.max(change) == pytest.approx(0.02, abs=1e-12)
    assert stats["max_relative_change"] <= 0.02
    assert stats["max_relative_change"] == pytest.approx(np.max(change), abs=1e-12)
    assert 0 < stats["step"] < 1
    assert np.all(result >= np.minimum(anchor, candidate))
    assert np.all(result <= np.maximum(anchor, candidate))
    assert abs(np.mean((result - anchor) * density)) < 1e-14


def test_nyquist_and_zero_power() -> None:
    """Guard even a lone Nyquist mode and prohibit adding power to empty shells."""
    density = np.ones((8,) * 3)
    mode = (-1.0) ** np.indices(density.shape)[2] / 8
    candidate = 0.5 + 2 * mode
    _, stats = guard(0.5 + mode, candidate, density, 16)
    assert stats["step"] == pytest.approx(np.sqrt(1.015) - 1, abs=1e-12)
    anchor = 0.5 * density
    result, stats = guard(anchor, candidate, density, 16)
    assert stats == {"step": 0.0, "max_relative_change": 0.0}
    np.testing.assert_array_equal(result, anchor)
    _, stats = guard(anchor, anchor, density, 16)
    assert stats == {"step": 1.0, "max_relative_change": 0.0}


def test_tiny_power() -> None:
    """Keep the bound meaningful even if unscaled squared amplitudes underflow."""
    density = np.ones((8,) * 3)
    mode = (-1.0) ** np.indices(density.shape)[0] / 8
    _, stats = guard(1e-180 * (0.5 + mode), 1e-180 * (0.5 + 2 * mode), density, 16)
    assert stats["step"] == pytest.approx(np.sqrt(1.015) - 1, abs=1e-12)
    assert stats["max_relative_change"] <= 0.015


def test_invalid_inputs() -> None:
    """Reject inconsistent projections and invalid shell parameters."""
    x = np.full((4,) * 3, 0.5)
    for candidate, density, box, tol in [
        (x[:2], x, 16, 0.01),
        (x * np.nan, x, 16, 0.01),
        (3 * x, x, 16, 0.01),
        (x / 2, x, 16, 0.01),
        (x, -x, 16, 0.01),
        (x, x, 0, 0.01),
        (x, x, 16, -0.01),
        (x, x, 16, np.nan),
    ]:
        with pytest.raises(ValueError, match=r".+"):
            guard(x, candidate, density, box, tolerance=tol)
