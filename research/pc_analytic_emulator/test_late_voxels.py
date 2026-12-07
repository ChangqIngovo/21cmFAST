"""Generalization on a known local residual and periodic translation symmetry."""

import json
import unittest

import numpy as np

from research.pc_analytic_emulator.late_voxels import VoxelFit, voxel_delta


def fixture(seed):
    rng = np.random.default_rng(seed)
    atoms = rng.uniform(.7, 1.3, size=(12, 12, 12))
    source = .3 * atoms
    neutral = rng.uniform(.06, .20, size=atoms.shape)
    es = rng.uniform(.10, .29, size=atoms.shape)
    residual = .4 * (es - np.sum(atoms * es) / atoms.sum())
    return source, atoms, es, neutral, neutral + residual


class VoxelResidualTest(unittest.TestCase):
    def test_heldout_and_periodic_inference(self):
        estimator = VoxelFit(max_voxels=1200)
        for seed in (2011, 2012, 2013):
            estimator.add(*fixture(seed), 256.)
        model = json.loads(json.dumps(estimator.fit(trees=15), allow_nan=False))
        source, atoms, es, neutral, truth = fixture(3199)
        native = (source, atoms, es, neutral)
        delta = voxel_delta(model, *native, 256.)
        self.assertLess(np.mean(abs(neutral + delta - truth)), .55 * np.mean(abs(neutral - truth)))
        shifted = voxel_delta(model, *(np.roll(a, 3, axis=0) for a in native), 256.)
        np.testing.assert_allclose(shifted, np.roll(delta, 3, axis=0), rtol=0., atol=1.e-14)
