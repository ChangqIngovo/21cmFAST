import unittest
import numpy as np

from research.pc_analytic_emulator.exposure_features import exposure_features as original
from .encoder import exposure, exposure_features


class TestAngleEncoder(unittest.TestCase):
    def test_deterministic_parallel_and_physics_reference(self):
        rng = np.random.default_rng(912)
        for n in (9, 12):
            atoms = np.exp(rng.normal(0., .4, size=(n,)*3))
            source = rng.uniform(.5, 2., size=atoms.shape) * atoms
            # Include a sparse patch with a guaranteed absence of local donors.
            source[:4] = 0.
            opts = dict(depth=4, gains=(.93, 1.07))
            serial = original(source, atoms, **opts)
            one = exposure_features(source, atoms, threads=1, **opts)
            two = exposure_features(source, atoms, threads=2, **opts)
            for old, a, b in zip(serial, one, two):
                np.testing.assert_allclose(a, old, rtol=5.e-13, atol=2.e-13)
                np.testing.assert_array_equal(a, b)

    def test_empty_and_delayed_onset(self):
        c = np.ones((8,8,8))
        for s in (np.zeros_like(c), np.full_like(c, 1.3)):
            opts = dict(depth=3, onset=np.ones_like(c), gains=(1.,1.))
            for new, old in zip(exposure_features(s,c,threads=2,**opts), original(s,c,**opts)):
                np.testing.assert_allclose(new,old,rtol=2.e-13,atol=2.e-13)
        with self.assertRaises(ValueError):
            exposure(c, np.zeros_like(c))
        with self.assertRaises(ValueError):
            exposure(c,c,threads=-1)


class TestExposureCache(unittest.TestCase):
    def test_reuse_distinct_warm_starts_and_detect_corruption(self):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from research.pc_analytic_emulator.late_campaign.neural_runtime import encoder

        rng = np.random.default_rng(32)
        src = rng.uniform(0., 2., (8,)*3)
        cap = rng.uniform(.2, 1., src.shape)
        with TemporaryDirectory() as tmp, patch.dict(os.environ, PC_NEURAL_EXPOSURE_CACHE=tmp):
            cold = encoder.exposure(src, cap, depth=2, threads=1)
            continued = encoder.exposure_features(src, cap, depth=2, onset=cold[3], threads=1)
            with patch.object(encoder, "_calculate", side_effect=AssertionError("cache miss")):
                again = encoder.exposure_features(src.copy(), cap.copy(), depth=2, onset=cold[3].copy(), threads=2)
            for saved, expected in zip(again, continued):
                np.testing.assert_array_equal(saved, expected)
            paths = list(Path(tmp).glob("*/fields.npy"))
            self.assertEqual(len(paths), 2)
            for path in paths:
                with path.open("r+b") as out:
                    out.seek(-1, os.SEEK_END)
                    byte = out.read(1)[0]
                    out.seek(-1, os.SEEK_END)
                    out.write(bytes([byte ^ 1]))
            with self.assertRaisesRegex(ValueError, "checksum"):
                encoder.exposure(src, cap, depth=2, threads=1)
