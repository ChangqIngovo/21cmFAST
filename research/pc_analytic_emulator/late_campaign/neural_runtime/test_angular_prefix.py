"""Check high-order pooled exposure against independent, ungrouped ray deposits."""

import numpy as np
import pytest

from research.pc_analytic_emulator import exposure_features as serial
from research.pc_matched.rt import directions

from . import encoder


@pytest.mark.parametrize(("n", "angle_count"), [(8, 384), (8, 1536), (9, 1536)])
def test_angle_deposits_match_serial_ray_integral(n, angle_count):
    """Compare raw near/far exposure, finite-domain escape, and final opening times."""
    rng = np.random.default_rng(913)
    atoms = np.exp(rng.normal(0.0, 0.4, (n,) * 3))
    source = atoms * rng.uniform(0.7, 1.8, atoms.shape)
    source[1, :, :3] = 0.0
    source[2, 1, 1] = 6.0
    init = np.divide(atoms, source, out=np.ones_like(atoms), where=source > atoms)
    starts, unfolded, weights = serial._offsets(2 * n, angle_count)
    offsets = np.ascontiguousarray((unfolded + n // 2) % n - n // 2)
    shared = [x.ctypes.data for x in (starts, offsets, weights, source, atoms)]

    current = init.copy()
    near, far, updated = (np.empty_like(atoms) for _ in range(3))
    tail = np.empty(1)
    for _ in range(3):
        serial._kernel().time_features(
            n,
            angle_count,
            *shared,
            current.ctypes.data,
            0.93,
            1.07,
            0.0,
            *[x.ctypes.data for x in (updated, near, far, tail)],
        )
        current, updated = updated, current
    expected = (current, near, far, tail)
    one = None
    for threads in (1, 2):
        estimate = init.copy()
        output = (estimate, np.empty_like(atoms), np.empty_like(atoms), np.empty(1))
        status = encoder._kernel()(
            n,
            angle_count,
            3,
            threads,
            *shared,
            estimate.ctypes.data,
            0.93,
            1.07,
            *[x.ctypes.data for x in output[1:]],
        )
        assert status == 0
        for i, (value, truth) in enumerate(zip(output, expected, strict=True)):
            np.testing.assert_allclose(value, truth, atol=2e-12, rtol=2e-12)
            if one is not None:
                np.testing.assert_array_equal(value, one[i])
        one = output


@pytest.mark.parametrize("n", [8, 9])
def test_packed_offsets_preserve_ray_prefixes(n):
    """Independent scalar traversal covers face ties and both even/odd boundaries."""
    vectors, weights = directions(26)
    starts, packed, new_weights = serial._offsets(n, 26)
    np.testing.assert_array_equal(new_weights, weights)
    for i, vec in enumerate(vectors):
        spacing = np.divide(1.0, np.abs(vec), out=np.full(3, np.inf), where=vec != 0)
        times = spacing / 2
        cell = np.zeros(3, dtype=int)
        path = []
        while True:
            step = times <= times.min() + 1e-10
            cell[step] += np.sign(vec[step]).astype(int)
            times[step] += spacing[step]
            if np.any(cell < -(n // 2)) or np.any(cell > (n - 1) // 2):
                break
            path.append(cell.copy())
        np.testing.assert_array_equal(packed[starts[i] : starts[i + 1]], path)
