"""Decision tests for redshift-wide input and cell-weight ablations."""
import unittest

from . import core_ablation as ablation


def candidate(mae, worst, failures=0):
    return dict(failed_epochs=[{}] * failures, worst_MAE={"value": worst}, equal_seed_mean_MAE=mae,
                worst_raw={"value": .001}, worst_normalized={"value": .001})


class CoreAblationTest(unittest.TestCase):
    def test_worst_epoch_before_average_and_diagnostic_pass_count(self):
        rows = {"compact8_w2": candidate(.01, .02), "full32_w4": candidate(.005, .03),
                "full32_w1": candidate(.001, .01, failures=1)}
        self.assertEqual(ablation.ranking(rows), ["compact8_w2", "full32_w4", "full32_w1"])

    def test_inputs_break_exact_ties(self):
        rows = {k:candidate(.01, .02) for k in ("full32_w1","compact8_w1","profile_only")}
        self.assertEqual(ablation.ranking(rows), ["profile_only","compact8_w1","full32_w1"])

    def test_early_epoch_core_gate_and_saturation(self):
        def metric(q, n, p, tp):
            return dict(teacher_xHI_mass=q, teacher_nonzero_cells=n, prediction_nonzero_cells=p,
                        raw_shells_pass=True if q else None, mass_normalized_shells_pass=True if q else None,
                        passed=True, cores_gt_0p9=dict(teacher=n, predicted=p, tp=tp,
                          precision=(tp/p if p else None), recall=(tp/n if n else None),
                          iou=(tp/(n+p-tp) if n+p-tp else None)))

        original = metric(.8, 10, 10, 10)
        wrong = metric(.8, 10, 15, 10)
        ablation.assess(wrong, original)
        self.assertFalse(wrong["strict_pass"])
        self.assertIn("all_epoch_core_precision_recall_or_absence", wrong["strict_failed_checks"])
        empty = metric(0.,0,0,0)
        ablation.assess(empty, empty)
        self.assertTrue(empty["strict_pass"])
        self.assertIsNone(empty["raw_shells_pass"])
