import unittest

import numpy as np

from .conservative import solve


class ConservativeSharingTests(unittest.TestCase):
    def test_analytic_periodic_neighbor_absorption(self):
        # The source cell absorbs one photon. At radius 1 its 26 neighbors
        # each receive one of its 27 photons; one photon goes on to radius 2.
        c = np.ones((9,) * 3)
        s = np.zeros_like(c)
        s[0, 0, 0] = 28.
        x, audit = solve(s, c)
        first = audit["passes"][0]
        self.assertAlmostEqual(first["absorbed"], 26.)
        self.assertAlmostEqual(first["debited"], 26.)
        for corner in ((1, 1, 1), (8, 8, 8), (8, 0, 0)):
            self.assertLess(x[corner], 1e-14)
        self.assertAlmostEqual((1 - x).sum(), 28.)
        self.assertGreater(x[4, 4, 4], x[2, 2, 2])

    def test_overlapping_donors_and_uniform_mixing(self):
        c = np.ones((8,) * 3)
        s = np.zeros_like(c)
        s[2, 2, 2], s[2, 2, 3] = 40., 75.
        x, audit = solve(s, c)
        for p in audit["passes"]:
            self.assertAlmostEqual(p["debited"], p["absorbed"], places=12)
            self.assertAlmostEqual(p["signed_ledger"], 0., places=12)
        self.assertGreater(audit["final_mixing_fraction"], 0.)
        self.assertAlmostEqual(audit["reservoir"], 0.)
        self.assertAlmostEqual((1 - x).sum(), s.sum())
        self.assertTrue(np.all((0 <= x) & (x <= 1)))
        shift = (3, -2, 7)
        shifted, _ = solve(np.roll(s, shift, (0, 1, 2)), c)
        np.testing.assert_allclose(shifted, np.roll(x, shift, (0,1,2)), atol=1e-14)

    def test_continuity_at_cell_and_global_thresholds(self):
        c = np.ones((6,) * 3)
        s = np.zeros_like(c)
        step = 1e-7
        for threshold in (1., 28., c.size):
            s[0, 0, 0] = threshold - step
            before, left = solve(s, c)
            s[0, 0, 0] = threshold + step
            after, right = solve(s, c)
            self.assertLessEqual(np.max(np.abs(before - after)), 2.01 * step)
            self.assertAlmostEqual(np.sum(before - after) + right["reservoir"] - left["reservoir"],
                                   2. * step, places=11)
            self.assertLess(max(left["relative_photon_residual"], right["relative_photon_residual"]), 1e-12)
        self.assertTrue(np.all(after == 0))
        self.assertAlmostEqual(right["reservoir"], step, places=11)

    def test_capacity_weighted_ledger_distinguishes_slope_from_morphology(self):
        c = np.ones((8,) * 3)
        c[:4] = 4.
        central = np.zeros_like(c)
        central[2, 0, 0] = 80.
        shifted = np.roll(central, 4, axis=0)
        for amplitude in (.9, 1., 1.1):
            a, _ = solve(amplitude * central, c)
            b, _ = solve(amplitude * shifted, c)
            self.assertAlmostEqual(np.sum(c * (a-b)), 0., places=11)
            self.assertGreater(abs(np.mean(a-b)), .03)
            self.assertAlmostEqual(np.sum(c * (1.-a)), 80. * amplitude, places=11)

    def test_zero_budget_vacuum_and_invalid_inputs(self):
        c = np.ones((4,) * 3)
        c[0] = 0
        x, audit = solve(np.zeros_like(c), c)
        np.testing.assert_array_equal(x, c > 0)
        self.assertEqual(audit["relative_photon_residual"], 0.)
        x, audit = solve(np.ones_like(c), np.zeros_like(c))
        self.assertEqual(audit["reservoir"], c.size)
        self.assertFalse(np.any(x))
        for bad in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                solve(np.full(c.shape, bad), c)
        with self.assertRaises(ValueError):
            solve(np.zeros_like(c), c[0])

    def test_threaded_slabs_and_mass_weighted_inventory(self):
        rng = np.random.default_rng(302)
        c = rng.uniform(.2, 3., (32,) * 3)
        s = rng.lognormal(mean=-.9, sigma=1.1, size=c.shape)
        one, a = solve(s, c)
        many, b = solve(s, c, threads=4)
        np.testing.assert_array_equal(one, many)
        self.assertEqual(a, b)
        self.assertLess(a["relative_photon_residual"], 1.e-12)
        self.assertAlmostEqual(np.sum(c * (1.-one)) / np.sum(s), 1., places=13)


if __name__ == "__main__":
    unittest.main()
