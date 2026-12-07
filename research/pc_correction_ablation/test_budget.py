import json
import unittest

import numpy as np

from . import budget


class BoundedBudgetTests(unittest.TestCase):
    def setUp(self):
        self.cap = np.ones((4, 4, 4))
        self.native = np.full_like(self.cap, .07)
        self.upper = np.ones_like(self.cap)

    def record(self, loading, baseline, upper=None):
        return budget.observe(self.native, self.cap*loading, self.cap, 7.,
                              self.upper if upper is None else upper, baseline)

    def test_can_reduce_and_increase_a_frozen_inventory(self):
        for q_base, q_teacher in ((.024122, .003260), (0., .12)):
            r = self.record(1.2, q_base)
            model = json.loads(json.dumps(budget.fit([(r, q_teacher)])))
            q, reserve = budget.predict(model, json.loads(json.dumps(r)))
            self.assertAlmostEqual(q, q_teacher, places=14)
            self.assertAlmostEqual(reserve + self.cap.size*(1.-q), self.cap.size*1.2, places=13)

    def test_exact_exhaustion_and_zero_source(self):
        r = self.record(1.2, .01)
        model = budget.fit([(r, 0.)])
        self.assertEqual(budget.predict(model, r)[0], 0.)
        self.assertEqual(budget.predict(model, self.record(0., 1.)), (1., 0.))
        exhausted = self.record(1.2, 0., np.zeros_like(self.cap))
        q, reserve = budget.predict(model, exhausted)
        self.assertEqual(q, 0.)
        self.assertAlmostEqual(reserve, self.cap.size*.2)

    def test_identical_native_inputs_give_the_same_fitted_residual_in_any_order(self):
        r = self.record(1.2, .09)
        # Include the whole tied group at the neighborhood boundary.
        samples = [(r, .03)]*30 + [(r, .11)]*15
        q1, _ = budget.predict(budget.fit(samples), r)
        q2, _ = budget.predict(budget.fit(reversed(samples)), r)
        self.assertAlmostEqual(q1, q2, places=14)
        self.assertGreater(q1, .03)
        self.assertLess(q1, .11)

    def test_photon_limited_transfer_and_fixed_bounds(self):
        train = self.record(1.4, .5)
        model = budget.fit([(train, .001)])
        r = self.record(.05, .97)
        q, reserve = budget.predict(model, r)
        self.assertGreaterEqual(q, r["lower"])
        self.assertLessEqual(q, r["ceiling"])
        self.assertAlmostEqual(reserve + self.cap.size*(1.-q), self.cap.size*.05, places=13)
        fixed = self.record(.1, .9, np.full_like(self.cap, .9))
        only_fixed = budget.fit([(fixed, .9)])
        self.assertEqual(budget.predict(only_fixed, train)[0], .5)
        with self.assertRaisesRegex(ValueError, "outside"):
            budget.fit([(r, .5)])


if __name__ == "__main__":
    unittest.main()
