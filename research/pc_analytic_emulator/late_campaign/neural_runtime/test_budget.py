import json
import unittest

import numpy as np

from . import budget, encoder


class BudgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = np.ones((8,)*3)
        i = np.indices(c.shape)[0]
        s = np.where(i < 4, 2.2, .3)
        upper = np.maximum(1.-s, 0.)
        cls.snapshot = (upper.copy(), s, c, 7., upper)
        cls.context = encoder.exposure(s, c)
        load, near, far, _, _ = cls.context
        truth = np.clip(1.-load-near-.86*far, 0., upper)
        cls.live = (*cls.snapshot, truth)
        terminal = (np.zeros_like(c), 1.9*c, c, 5., np.zeros_like(c), np.zeros_like(c))
        weak = (.8*c, .2*c, c, 9., .8*c, .8*c)
        cls.model = budget.fit(lambda: iter((cls.live, terminal, weak)))

    def test_fit_and_count_units(self):
        x, s, c, z, upper = self.snapshot
        model = json.loads(json.dumps(self.model))
        self.assertEqual(len(model['centers']), 3)
        self.assertEqual(len(model['weights']), 6)
        self.assertEqual(model['training_snapshots'], 3)
        self.assertGreater(np.linalg.norm(model['weights']), 1.e-3)
        q, reserve = budget.predict(model, *self.snapshot, exposure=self.context)
        self.assertAlmostEqual(q, np.average(self.live[-1], weights=c), places=6)
        self.assertGreater(q, 0.)
        self.assertLessEqual(q, np.average(upper, weights=c))
        self.assertAlmostEqual(reserve + (1.-q)*c.sum(), s.sum(), places=10)
        scaled, photons = budget.predict(model, x, 17.*s, 17.*c, z, upper)
        self.assertAlmostEqual(scaled, q, places=12)
        self.assertAlmostEqual(photons, 17.*reserve, places=9)

    def test_endpoints(self):
        c = self.snapshot[2]
        zero = np.zeros_like(c)
        self.assertEqual(budget.predict(self.model, c, zero, c, 20., c), (1., 0.))
        q, reserve = budget.predict(self.model, zero, c*2., c, 4., zero)
        self.assertEqual(q, 0.)
        self.assertEqual(reserve, c.sum())
        self.assertGreater(self.snapshot[1].sum(), c.sum())
        self.assertGreater(budget.predict(self.model, *self.snapshot)[0], 0.)

    def test_terminal_labels_and_reusable_exposure(self):
        x, s, c, z, upper = self.snapshot
        zero = np.zeros_like(c)
        # A synthetic high external dose exhausts all local pockets.
        context = (s/c, 2.*c, zero, zero, 0.)
        calls = []
        def encoded(src, cap):
            calls.append(src.shape)
            return context
        saturated = budget.fit([(*self.snapshot, zero)], exposure_fn=encoded)
        live = budget.fit([(*self.snapshot, .001*upper)], exposure_fn=encoded)
        self.assertEqual(calls, [x.shape]*2)
        self.assertEqual(budget.predict(saturated, *self.snapshot, exposure=context)[0], 0.)
        self.assertAlmostEqual(budget.predict(live, *self.snapshot, exposure=context)[0],
                               np.average(.001*upper, weights=c))
        self.assertGreater(budget.predict(saturated, *self.snapshot, exposure=self.context)[0], 0.)

    def test_geometry_and_teacher_consistency(self):
        r = np.ones((9,)*3)
        with self.assertRaises(ValueError):
            budget.predict(self.model, r, r, r, 5., r)
        n = self.snapshot[2]
        with self.assertRaises(ValueError):
            budget.fit([(n, .1*n, n, 5., n, .4*n)])
        with self.assertRaises(ValueError):
            budget.fit([])
