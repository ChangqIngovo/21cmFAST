import unittest
from unittest.mock import patch

import numpy as np

from research.pc_analytic_emulator.late_campaign.neural_runtime import budget, field, network
from .paired import _budget_trace, neutral_mass, predict_pair


class MassIntervention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(883)
        c = rng.uniform(.7, 1.4, size=(8, 8, 8))
        s = c * np.where(np.indices(c.shape)[0] < 4, 2.2, .3)
        upper = np.clip(1.-s/c, 0., 1.)
        cls.inputs = (upper.copy(), s, c, 7., upper)
        cls.model = network.fit([(*cls.inputs, .45*upper)], epochs=1)

    def test_replays_exact_network_with_same_target_and_anchors(self):
        args = self.inputs
        target, nominal_reserve = budget.predict(self.model["budget"], *args)
        self.assertGreater(target, 0.)
        self.assertLess(target, neutral_mass(args[-1], args[2]))
        ix = np.flatnonzero(args[-1])[:8]
        anchor = (ix, np.full(8, .4), np.full(8, .12))
        with patch.object(field.arrival_readout, "anchors", return_value=anchor):
            expected, _ = network.predict(self.model, *args)
            baseline, reserve, oracle, trace = predict_pair(self.model, *args, target)
            np.testing.assert_array_equal(baseline, expected)
            np.testing.assert_array_equal(oracle, baseline)
            self.assertEqual(reserve, nominal_reserve)
            self.assertAlmostEqual(trace["baseline_target_mass"], target)
            changed = predict_pair(self.model, *args, .48*target)[2]
            direct = field.predict(self.model["field"], *args, target=.48*target)
            np.testing.assert_array_equal(changed, direct)
            self.assertAlmostEqual(neutral_mass(changed, args[2]), .48*target, places=14)
            self.assertTrue(np.all((changed >= 0.) & (changed <= args[-1])))

    def test_zero_and_positive_counterfactuals(self):
        x,s,c,z,u = self.inputs
        zero = np.zeros_like(c)
        b, _, oracle, _ = predict_pair(self.model, *self.inputs, 0.)
        self.assertGreater(np.max(b), 0.)
        np.testing.assert_array_equal(oracle, zero)
        # A predicted zero must not skip the spatial decoder when the injected
        # mass is positive. This synthetic angular context exhausts every cell.
        model = dict(self.model, budget=dict(self.model["budget"], terminal=True))
        context = (s/c, 3.*np.ones_like(c), zero, zero, 0.)
        with patch.object(field, "exposure", return_value=context):
            b, _, oracle, trace = predict_pair(model, *self.inputs, .03)
        np.testing.assert_array_equal(b, zero)
        self.assertAlmostEqual(neutral_mass(oracle, c), .03)
        self.assertFalse(trace["teacher_mass_reachable"])
        for args, t in (((u, 0.*s, c, z, np.ones_like(c)), 1.), ((x, 2.*c, c, z, zero), 0.)):
            b, _, oracle, trace = predict_pair(self.model, *args, t)
            np.testing.assert_array_equal(oracle, b)
            self.assertTrue(trace["teacher_mass_reachable"])
            self.assertIsNone(trace["fitted_gain"])
        with self.assertRaises(ValueError):
            predict_pair(self.model, *self.inputs, 1.)
        with self.assertRaises(ValueError):
            predict_pair(self.model, x, .1*c, c, z, np.ones_like(c), .25)

    def test_gain_range_and_discontinuous_fallback(self):
        c = np.ones((2,)*3)
        model = dict(origin=[0.,0.], span=[1.,1.], centers=[[0.,0.]],
                     weights=[0.,-3.,0.,0.], terminal=False, unresolved_mass=.8)

        def trace(target, base=0., far=.2):
            return _budget_trace(model, c.sum(), 0., 1., np.array([.9, .1]), c, c,
                                 base*c, far*c, target)

        # Positive outputs fill (0,0.2]; an exactly zero dose deficit gives 0.8.
        t = trace(0.)
        self.assertEqual(t["fitted_gain"], -1.)
        self.assertTrue(t["gain_on_boundary"])
        self.assertTrue(t["fallback_applied"])
        self.assertFalse(t["teacher_mass_reachable"])
        self.assertEqual(t["best_gain_mass_error_infimum"], 0.)
        self.assertTrue(trace(.1)["teacher_mass_reachable"])
        self.assertTrue(trace(.8)["teacher_mass_reachable"])
        self.assertFalse(trace(.5)["teacher_mass_reachable"])
        self.assertAlmostEqual(trace(.5)["best_gain_mass_error_infimum"], .3)
        # A strictly positive gain floor cannot reach a smaller live inventory.
        t = trace(.04, base=.25, far=.05)
        self.assertFalse(t["teacher_mass_reachable"])
        self.assertAlmostEqual(t["gain_mass_min"], .2)
        self.assertAlmostEqual(t["best_gain_mass_error_infimum"], .16)
        # A constant zero raw response with forced fallback admits only that value.
        t = trace(.1, base=-.4, far=.2)
        self.assertFalse(t["teacher_mass_reachable"])
        self.assertEqual(t["baseline_target_mass"], .8)
        self.assertAlmostEqual(t["best_gain_mass_error_infimum"], .7)
