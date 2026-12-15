"""Analytic checks of the periodic C²-Ray/ES morphology estimator."""

import json

import numpy as np
import pytest

from research.pc_transfer_emulator.photon_accounting.c2ray_es_mfp import (
    _paths,
    _sample,
    mfp,
)


def test_empty_and_fully_censored():
    mask = np.zeros((4, 4, 4), bool)
    empty = mfp(mask)
    assert empty["phase_fraction"] == empty["rays"] == 0
    assert empty["restricted_mean_cMpc"] is empty["censored_fraction"] is None
    assert empty["survival"] == empty["dP_dlnR"] == []
    full = mfp(~mask, 128)
    assert full["restricted_mean_cMpc"] == 128
    assert full["censored_fraction"] == min(full["survival"]) == 1
    assert max(full["dP_dlnR"]) == 0
    json.dumps([empty, full], allow_nan=False)


def test_exact_crossings_and_periodic_boundary():
    mask = np.zeros((4, 4, 4), bool)
    mask[[0, -1], 0, 0] = True
    mask[1, 1, 1] = True
    cells = np.array([[0, 0, 0], [3, 0, 0], [0, 0, 0]])
    direction = np.array([[-1, 0, 0], [1, 0, 0], [1, 1, 1]], float)
    direction[-1] /= np.sqrt(3)
    lengths = _paths(mask, cells, np.full((3, 3), 0.25), direction)
    np.testing.assert_allclose(lengths, [1.25, 1.75, 1.75 * np.sqrt(3)])


def test_uniform_origins_and_common_rays():
    a = np.zeros((8, 8, 8), bool)
    a[2:6] = True
    b = np.ones_like(a)
    ca, oa, da = _sample(a, 4096, 91)
    cb, ob, db = _sample(b, 4096, 91)
    overlap = a[tuple(cb.T)]
    assert a[tuple(ca.T)].all() and overlap.any()
    np.testing.assert_array_equal(ca[overlap], cb[overlap])
    np.testing.assert_array_equal(oa, ob)
    np.testing.assert_array_equal(da, db)
    np.testing.assert_allclose(np.linalg.norm(da, axis=1), 1)
    assert mfp(a, seed=92, rays=128) == mfp(a, seed=92, rays=128)


@pytest.mark.parametrize("width", [4, 12])
def test_analytic_periodic_slab(width):
    # For a slab of width d, R is the ratio of independent uniform
    # variates on [0,d] (remaining depth) and [0,1] (absolute cosine).
    mask = np.zeros((16, 16, 16), bool)
    mask[:width] = True
    result = mfp(np.roll(mask, -2, axis=0), box_len=16, rays=32768, seed=1)
    r = np.asarray(result["radius_cMpc"])
    expected = np.where(r < width, 1 - r / (2 * width), width / (2 * r))
    np.testing.assert_allclose(result["survival"], expected, atol=0.012)
    mean = width * (0.75 + 0.5 * np.log(16 / width))
    assert result["restricted_mean_cMpc"] == pytest.approx(mean, abs=0.12)
    area = np.dot(result["dP_dlnR"], np.diff(np.log(r)))
    total = area + result["censored_fraction"] + result["underflow_fraction"]
    assert total == pytest.approx(1)
    assert result["censored_fraction"] == result["survival"][-1]
    json.dumps(result, allow_nan=False)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        mfp(np.zeros((3, 3, 3)))
    with pytest.raises(ValueError):
        mfp(np.zeros((4, 4, 5), bool))
    with pytest.raises(ValueError):
        mfp(np.ones((2, 2, 2), bool), rays=0)
    with pytest.raises(ValueError):
        mfp(np.ones((2, 2, 2), bool), box_len=np.inf)
