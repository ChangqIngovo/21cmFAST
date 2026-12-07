"""Regression checks for the native-only neutral inventory head."""
import json
import unittest

import numpy as np

from .late_budget import budget_features, fit_budget, predict_neutral_mass


class LateBudgetTests(unittest.TestCase):
    def setUp(self):
        # All photon-surplus examples include both exact and near endpoints.
        self.cap = np.arange(1, 65, dtype=float).reshape(4, 4, 4)
        self.X, self.y, self.seeds = [], [], []
        for seed in range(4):
            for q, target in [(0., 0.), (1.e-4, 0.), (.003, .002), (.07, .05),
                              (.16, .155), (.52, .52), (1., 1.)]:
                load = 0. if q == 1 else 1.1 if q < .2 else 1. - q
                self.X.append(self.native(q, load))
                self.y.append(target)
                self.seeds.append(seed)
        self.flags = np.array(self.y) == 0
        self.model = json.loads(json.dumps(fit_budget(self.X, self.y, self.flags, self.seeds),
                                           allow_nan=False))

    def native(self, q, photons_per_atom):
        return budget_features(photons_per_atom * self.cap, self.cap,
                               np.full_like(self.cap, q), np.full_like(self.cap, q))

    def test_exact_and_near_endpoints(self):
        self.assertIsNotNone(self.model["endpoint"])
        self.assertEqual(predict_neutral_mass(self.model, self.native(.00008, 1.1)), 0.)
        self.assertAlmostEqual(predict_neutral_mass(self.model, self.native(.003, 1.1)), .002, places=10)
        self.assertEqual(predict_neutral_mass(self.model, self.native(1., 0.)), 1.)
        self.assertGreaterEqual(predict_neutral_mass(self.model, self.native(.0001, .90)), .0999999999)

    def test_seed_label_and_feasibility_checks(self):
        x = self.native(.18, .82)
        for factor in (1.e-9, 1.e7):
            a = self.cap * factor
            other = budget_features(.82*a, a, np.full_like(a,.18), np.full_like(a,.18))
            np.testing.assert_allclose(x, other, rtol=1.e-14, atol=1.e-16)
        bad = self.flags.copy()
        bad[0] = False
        with self.assertRaisesRegex(ValueError, "labels"):
            fit_budget(self.X, self.y, bad, self.seeds)
        with self.assertRaisesRegex(ValueError, "labels"):
            fit_budget([self.native(.8,.2)], [.5], np.array([False]), [0])

    def test_no_new_endpoint_without_cross_seed_support(self):
        with_one_seed = fit_budget(self.X[:7], self.y[:7], self.flags[:7], self.seeds[:7])
        self.assertIsNone(with_one_seed["endpoint"])
        self.assertGreater(predict_neutral_mass(with_one_seed, self.native(.00008, 1.1)), 0.)

    def test_identical_native_inputs_cannot_separate_conflicting_labels(self):
        x = [self.native(.002, 1.1)] * 8
        y = [.001, 0.] * 4
        fit = fit_budget(x, y, np.asarray(y) == 0., np.repeat([4, 5, 6, 7], 2))
        self.assertIsNone(fit["endpoint"])
        self.assertGreater(predict_neutral_mass(fit, x[0]), 0.)

    def test_recovers_a_baseline_false_saturation_from_supervised_neighbours(self):
        cap = self.cap
        base = np.zeros_like(cap)
        es = np.full_like(cap, .10)
        x = budget_features(1.12 * cap, cap, es, base)
        fit = fit_budget([x] * 3, [.001, .002, .003], [False] * 3, [14, 15, 16])
        self.assertAlmostEqual(predict_neutral_mass(fit, x), .002)


if __name__ == "__main__":
    unittest.main()
