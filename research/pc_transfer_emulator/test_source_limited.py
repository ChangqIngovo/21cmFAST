import unittest
import numpy as np

from research.pc_analytic_emulator.late_candidate import OPACITY_PREFACTOR
from research.pc_matched.rt import MPC_CM, directions
from . import source_limited


class TestSourceLimited(unittest.TestCase):
    def test_geometry_and_opacity_match_reference(self):
        v, _ = directions(96)
        face = .5 / np.maximum(abs(v), np.finfo(float).tiny)
        times = np.sort(face, axis=1)
        first = times[:, 0]
        second = np.minimum(times[:, 1], 3*first)
        self.assertLess(first.max(), second.min())
        self.assertEqual(first.min(), source_limited._shortest_origin_chord())
        self.assertAlmostEqual(OPACITY_PREFACTOR, 2.7173135802469135e-18*2.06445302513783e-7*MPC_CM, places=13)

    def test_accepts_optically_thick_counts_only(self):
        c = np.ones((32,)*3)
        s = np.full_like(c, .002)
        y, reserve = source_limited.predict(s, c, 12.)
        np.testing.assert_array_equal(y, 1.-s/c)
        self.assertEqual(reserve, 0.)
        s[0,0,0] = 1.03
        self.assertIsNone(source_limited.predict(s, c, 12.))
        self.assertIsNone(source_limited.predict(.01*c, c, 0., box_len=1.))

    def test_zero_and_unrepresentable_counts(self):
        c = np.ones((32,)*3)
        y, reserve = source_limited.predict(0.*c, c, 0.)
        np.testing.assert_array_equal(y, c)
        self.assertEqual(reserve, 0.)
        self.assertIsNone(source_limited.predict(1.e-30*c, c, 12.))


if __name__ == "__main__":
    unittest.main()
