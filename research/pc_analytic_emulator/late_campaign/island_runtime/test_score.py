"""Regression cases for the relative spectrum and late core decision."""
import unittest

from .score import BAND, assess, audit_spectra


def field_metrics(qt, qp, powers, *, true_cells=40, predicted_cells=40, tp=40):
    raw = [abs(v) for v in powers if v is not None]
    union = true_cells + predicted_cells - tp
    return dict(teacher_xHI_mass=qt, prediction_xHI_mass=qp, passed=True,
                teacher_nonzero_cells=true_cells, prediction_nonzero_cells=predicted_cells,
                cores_gt_0p9=dict(teacher=true_cells, predicted=predicted_cells, tp=tp,
                                  precision=tp / predicted_cells if predicted_cells else None,
                                  recall=tp / true_cells if true_cells else None,
                                  iou=tp / union if union else None),
                bands={BAND: dict(defined=len(raw), undefined=len(powers) - len(raw),
                                  above_one_percent=sum(v > .01 for v in raw),
                                  shells=[dict(signed_error=v) for v in powers])})


class TestAudit(unittest.TestCase):
    def test_uniform_rescaling_separates_mass_and_shape(self):
        m = field_metrics(.1, .05, [-.75] * 8)
        audit_spectra(m)
        self.assertFalse(m["raw_shells_pass"])
        self.assertTrue(m["mass_normalized_shells_pass"])
        self.assertEqual(m["bands"][BAND]["mass_normalized_max_abs_error"], 0.)

    def test_endpoints_and_unresolved_shells(self):
        for qt, qp, cells, guess, powers, raw, shape, endpoint in (
            (0., 0., 0, 0, [None]*8, None, None, True),
            (0., .01, 0, 1, [None]*8, None, None, False),
            (.1, 0., 40, 0, [-1.]*8, False, False, False),
            (.1, .1, 40, 40, [0.]*7+[None], False, False, True),
        ):
            with self.subTest(qt=qt, qp=qp):
                m = field_metrics(qt, qp, powers, true_cells=cells, predicted_cells=guess, tp=min(guess, cells))
                audit_spectra(m)
                assess(m, m)
                self.assertIs(m["raw_shells_pass"], raw)
                self.assertIs(m["mass_normalized_shells_pass"], shape)
                self.assertIs(m["exact_endpoint_matches"], endpoint)
                self.assertEqual(m["strict_pass"], all(x is not False for x in (raw, shape, endpoint)))

    def test_partial_core_overlap_needs_precision_and_recall(self):
        for total, predicted, tp in [(40, 40, 1), (10, 40, 10), (40, 10, 10), (0, 10, 0)]:
            with self.subTest(total=total, predicted=predicted, tp=tp):
                m = field_metrics(.01, .01, [0.]*8, true_cells=total, predicted_cells=predicted, tp=tp)
                m["teacher_nonzero_cells"] = m["prediction_nonzero_cells"] = 100
                audit_spectra(m)
                assess(m, m)
                self.assertFalse(m["strict_pass"])
        m = field_metrics(.01, .01, [0.]*8, true_cells=100, predicted_cells=100, tp=90)
        audit_spectra(m)
        assess(m, m)
        self.assertTrue(m["strict_pass"])


if __name__ == "__main__":
    unittest.main()
