import json
import unittest

import numpy as np

from research.pc_analytic_emulator.late_campaign.island_runtime import correction_budget as budget


def row(seed, q, truth, load=1.2):
    cap = np.ones((3, 3, 3))
    return (np.full_like(cap, q), np.full_like(cap, load), cap, np.full_like(cap, truth), np.full_like(cap, q), seed)


class CorrectionBudgetTest(unittest.TestCase):
    def test_positive_mass_bounds_and_independent_ledger(self):
        native, src, cap, truth, frozen, seed = row(15, .1, .16)
        model = budget.fit([(native, src, cap, truth, frozen, seed)])
        self.assertFalse(model["endpoint_trained"])
        model = json.loads(json.dumps(model))
        baseline_reserve = float(np.sum(src - cap * (1. - frozen)))
        for upper, expected in ((.9, .16), (.13, .13)):
            target, reserve = budget.predict(model, native, src, cap, frozen, baseline_reserve, np.full_like(cap, upper))
            self.assertAlmostEqual(target, expected)
            self.assertAlmostEqual(np.sum(src) - reserve, (1 - target) * np.sum(cap))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            budget.predict(model, native, src, cap, frozen, 0., np.ones_like(cap))

    def test_preserves_independent_reserve_at_early_times(self):
        model = budget.fit([row(15, .1, .16)])
        for load in (0., 1.e-14, .12):
            native, src, cap, _, frozen, _ = row(8, 1.-load, 1.-load, load)
            target, reserve = budget.predict(model, native, src, cap, frozen, 0., np.ones_like(cap))
            self.assertEqual(reserve, 0.)
            self.assertAlmostEqual(target, 1. - load)

    def test_endpoint_requires_independent_seeds(self):
        examples = [row(s, q, t) for s in (1, 2, 3) for q, t in ((.002, 0.), (.085, .1))]
        model = budget.fit(examples)
        self.assertTrue(model["endpoint_trained"])
        x, src, c, _, frozen, _ = row(99, .001, 0.)
        target, reserve = budget.predict(model, x, src, c, frozen, (1.2 - .999) * c.sum(), np.ones_like(c))
        self.assertEqual(target, 0.)
        self.assertAlmostEqual(reserve, src.sum() - c.sum())


if __name__ == "__main__":
    unittest.main()
