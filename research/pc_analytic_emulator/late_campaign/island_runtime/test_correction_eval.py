import unittest

import numpy as np

from research.pc_analytic_emulator.late_campaign.island_runtime import correction_eval as ev


class CorrectionEvaluationTest(unittest.TestCase):
    def test_splits_and_missing_epochs(self):
        one = dict(seed=1, redshift=6., initial_conditions_sha256="A")
        two = dict(seed=2, redshift=6., initial_conditions_sha256="B")
        self.assertEqual(ev.check_split([one], [two], {2:[6.]}), {2:[6.]})
        for bad in (one, dict(two, initial_conditions_sha256="A"), dict(one, redshift=7.)):
            with self.assertRaises(ValueError):
                ev.check_split([one], [bad], None)
        with self.assertRaises(ValueError):
            ev.check_split([one], [two], {2:[6., 7.]})

    def test_rank_recall_credits_boundary_ties_fractionally(self):
        truth = np.array([1., 1., .1, .1])
        pred = np.array([.8, .4, .4, .1])
        self.assertEqual(ev.core_ranking(truth, pred), (.75, 2))
        self.assertEqual(ev.core_ranking(truth, np.ones(4)), (.5, 4))
        self.assertEqual(ev.core_ranking(np.zeros(4), pred), (None, None))

    def test_five_percent_gate_applies_to_shell_power(self):
        teacher = np.random.default_rng(2821).uniform(.1, .8, (32,)*3)
        cap = np.ones_like(teacher)
        for scale, passed in ((1.01, True), (1.03, False)):
            m = ev.score(teacher, cap, cap, teacher, scale*teacher, cap, None, 256., charged=False)
            self.assertEqual(m["low_k_defined"], 8)
            self.assertAlmostEqual(m["worst_low_k_fractional_error"], scale**2 - 1.)
            self.assertFalse(m["all_raw_low_k_within_one_percent"])
            self.assertEqual(m["all_raw_low_k_within_five_percent"], passed)
            self.assertEqual(m["low_k_above_five_percent"], 0 if passed else 8)
            self.assertTrue(m["all_normalized_low_k_within_five_percent"])

    def test_signed_correction_and_missing_neutral_core(self):
        cap = np.ones((8,)*3)
        native = np.full_like(cap, .5)
        truth = native.copy()
        truth[0,0,0], truth[1,0,0] = 1., 0.
        s = ev.score(native, cap, cap, truth, native, cap, cap.size*.5, 256., charged=True)
        self.assertEqual(s["increase_cells"], 1)
        self.assertEqual(s["decrease_cells"], 1)
        self.assertEqual(s["increase_MAE"], .5)
        self.assertEqual(s["decrease_MAE"], .5)
        self.assertEqual(s["core_recall"], 0)
        self.assertEqual(s["core_fn"], 1)
        self.assertEqual(s["signed_mass_error"], 0)
        self.assertIs(s["ledger_passed"], True)
        self.assertEqual(s["correction_fraction_recovered"], 0)
        zero = np.zeros_like(cap)
        empty = ev.score(zero, cap, cap, zero, zero, cap, 0., 256., charged=False)
        self.assertIsNone(empty["ledger_passed"])
        self.assertIsNone(empty["correction_fraction_recovered"])
        self.assertEqual(empty["low_k_defined"], 0)
        self.assertGreater(empty["low_k_undefined"], 0)
        self.assertIsNone(empty["core_recall"])
        self.assertIsNone(empty["core_iou"])
        self.assertIsNone(empty["all_raw_low_k_within_five_percent"])
        self.assertIsNone(empty["all_normalized_low_k_within_five_percent"])
