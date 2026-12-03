import unittest

from .summary import make_summary


def snapshot(seed, z, teacher, core, counts, powers):
    row = dict(split="development", seed=seed, z=z, teacher_mass=teacher, core_teacher=core,
               teacher_mass_reachable=bool(teacher), gain_on_boundary=False, fallback_applied=False,
               best_gain_mass_error_infimum=0.)
    for method, (tp, fp), error in zip(("baseline", "oracle"), counts, powers):
        values = dict(predicted_mass=teacher, MAE=.001, core_tp=tp, core_fn=core-tp, core_fp=fp,
                      low_k_spectral_status="defined" if error is not None else "zero_teacher_field",
                      low_k_defined=8 if error is not None else 0,
                      normalized_low_k_defined=8 if error is not None else 0,
                      worst_low_k_fractional_error=error, worst_normalized_low_k_fractional_error=error,
                      missed_saturation=False, false_saturation=False)
        row.update({f"{method}_{k}": v for k, v in values.items()})
    orig, oracle = counts
    row.update(recovered_fn=max(0, oracle[0]-orig[0]), new_fn=max(0, orig[0]-oracle[0]),
               persistent_fn=core-max(oracle[0], orig[0]), removed_fp=max(0, orig[1]-oracle[1]),
               new_fp=max(0, oracle[1]-orig[1]), persistent_fp=min(oracle[1], orig[1]))
    return row


class DiagnosticSummaryTests(unittest.TestCase):
    def test_paired_counts_have_the_correct_denominators(self):
        paired = snapshot(3, 6.25, .03, 20, [(18, 3), (19, 1)], [.051, .05])
        end = snapshot(3, 6.0, 0., 0, [(0, 7), (0, 0)], [None, None])
        # A zero prediction at positive teacher signal must fail the power check.
        missed = snapshot(3, 6.15, .001, 1, [(0, 0), (0, 0)], [None, .1])
        missed["baseline_missed_saturation"] = True
        missed["baseline_low_k_spectral_status"] = "zero_prediction_mean"
        out = make_summary([paired, end, missed], {"model": "freeze"})
        all_z = out["subsets"]["development_full"]
        self.assertEqual(all_z["snapshots_with_nonzero_teacher"], 2)
        self.assertEqual(all_z["snapshots_with_teacher_cores"], 2)
        self.assertEqual(all_z["power_transitions"]["fail_to_pass"], 1)
        self.assertEqual(all_z["baseline"]["incomplete_power_on_nonzero_teacher"], 1)
        self.assertEqual(all_z["morphology_transitions"]["both_fail"], 1)
        self.assertEqual(all_z["morphology_transitions"]["fail_to_pass"], 1)
        self.assertEqual(all_z["oracle_minus_baseline"]["core_fn"], -1)
        self.assertEqual(all_z["paired_cell_counts"]["removed_fp"], 9)
        self.assertEqual(all_z["baseline"]["empty_teacher_masks_with_predictions"], 1)
        self.assertEqual(all_z["teacher_mass_outside_gain_model"], 1)
        self.assertEqual(all_z["positive_teacher_mass_outside_gain_model"], 0)
        self.assertEqual(out["development_at_z6_25"], [paired])
        self.assertEqual(out["subsets"]["development_late"]["snapshots"], 2)

    def test_repeated_snapshot_is_rejected(self):
        row = snapshot(3, 6.25, .03, 10, [(9, 0), (10, 0)], [.04, .03])
        with self.assertRaisesRegex(ValueError, "Duplicate diagnostic snapshot"):
            make_summary([row, row], {})
