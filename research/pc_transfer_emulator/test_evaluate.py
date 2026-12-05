import unittest

import numpy as np

from . import evaluate


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6543)
        self.capacity = self.rng.uniform(.5, 1.5, (32, 32, 32))
        self.upper = np.ones_like(self.capacity)
        self.teacher = self.rng.uniform(0., 1., self.capacity.shape)

    def measure(self, teacher, prediction, *, reserve=0., source=None):
        if source is None:
            source = self.capacity * (1. - prediction)
        return evaluate.score(teacher, source, self.capacity, teacher, prediction, reserve, 7.,
                              upper=self.upper, include_shells=True)

    def test_identity_and_coverage(self):
        r = dict(seed=123, **self.measure(self.teacher, self.teacher))
        self.assertTrue(r["strict_pass"])
        self.assertTrue(r["both_power_pass"])
        self.assertEqual(r["low_k_defined"], 8)
        self.assertTrue(evaluate.summarize([r], expected_pairs=[(123, 7.)])["all_epochs_passed"])
        with self.assertRaisesRegex(ValueError, "coverage"):
            evaluate.summarize([r, r], expected_pairs=[(123, 7.)])
        with self.assertRaisesRegex(ValueError, "coverage"):
            evaluate.summarize([r], expected_pairs=[(123, 7.), (123, 6.5)])

    def test_empty_endpoint_is_separate_from_undefined_nonzero_power(self):
        y = np.zeros_like(self.teacher)
        endpoint = self.measure(y, y)
        self.assertTrue(endpoint["strict_pass"])
        self.assertIsNone(endpoint["both_power_pass"])
        self.assertFalse(self.measure(self.teacher, y)["strict_pass"])
        self.assertFalse(self.measure(y, self.teacher)["strict_pass"])
        constant = np.ones_like(y)
        r = evaluate.score(constant, y, constant, constant, constant, 0., 7., upper=constant)
        self.assertFalse(r["strict_pass"])
        self.assertFalse(r["both_power_pass"])
        self.assertEqual(r["low_k_defined"], 0)

    def test_bad_budget_fails_identity(self):
        r = self.measure(self.teacher, self.teacher, reserve=float(self.capacity.sum()))
        self.assertIn("ledger", r["strict_failures"])
        with self.assertRaisesRegex(ValueError, "reserve"):
            self.measure(self.teacher, self.teacher, reserve=None)

    def test_mean_normalization_cannot_hide_raw_failure(self):
        r = self.measure(self.teacher, .9*self.teacher)
        self.assertFalse(r["all_raw_low_k_within_five_percent"])
        self.assertTrue(r["all_normalized_low_k_within_five_percent"])
        self.assertFalse(r["both_power_pass"])

    def test_periodic_components_rank_ties_and_recovery(self):
        t = np.zeros((8,)*3)
        t[[0,-1],1,1] = .95
        before = np.zeros_like(t)
        before[0,1,1] = 1.
        p = t.copy()
        p[3,3,3] = .95
        s = evaluate.stage_score(t, p, before=before)
        self.assertEqual(s["predicted_largest_component_cells"], 2)
        self.assertEqual(s["predicted_components"], 2)
        self.assertAlmostEqual(s["core_topK_recall"], 2./3)
        self.assertEqual(s["recovered_fn"], 1)
        self.assertEqual(s["new_fn"], 0)


if __name__ == "__main__":
    unittest.main()
