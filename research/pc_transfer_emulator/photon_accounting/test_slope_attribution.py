import unittest

from .diagnose import inventory
from .slope_attribution import ARCHIVE, analyze, predictions, sign_score, terms


def example(emitted, escaped, pending, stock, covariance):
    absorbed = emitted-escaped-pending
    return inventory(dict(total_capacity=100, total_source_photons=emitted,
                          pc_absorbed_photons=absorbed, pc_escaped_photons=escaped,
                          pc_unresolved_photons=pending, es_inferred_ionized_atoms=stock,
                          pc_xHI_mass=1.-absorbed/100., pc_xHI_volume=1.-absorbed/100.-covariance,
                          es_xHI_mass=1.-stock/100., es_xHI_volume=1.-stock/100.+covariance))


class SlopeAttributionTests(unittest.TestCase):
    def test_super_saturation_separates_surplus_and_finite_path_loss(self):
        falling = example(85, 1, 4, 88, 0.)
        rising = example(130, 35, 10, 70, .02)
        d, residual = terms(falling, rising)
        self.assertLess(residual, 1.e-14)
        self.assertAlmostEqual(d["surplus"], .30)
        self.assertAlmostEqual(d["closed_mass"], -.15)
        self.assertAlmostEqual(d["unused_capacity_budget"], .10)
        self.assertAlmostEqual(d["stock_ion_excess"], -.33)
        self.assertAlmostEqual(predictions(d)["finite_inventory_only"], -.05)
        self.assertAlmostEqual(d["finite_volume"], -.07)

    def test_zero_prediction_does_not_count_as_correct(self):
        score = sign_score([1., .001, -.2, .4], [.1, -.2, .1, 0.], .01)
        self.assertEqual((score["same"], score["reversed"], score["unresolved_prediction"]), (1, 1, 1))

    def test_complete_gadi_and_sign_conventions(self):
        result = analyze(ARCHIVE / "budget_audit.csv")
        self.assertEqual((result["coevals"], len(result["by_redshift"])), (720, 48))
        sat = result["saturation"]
        self.assertEqual((sat["finite_volume_positive"], sat["finite_volume_at_least_floor"]), (102, 41))
        self.assertEqual(sat["by_arm"]["matched"], {"both_saturated": 48, "finite_contrast_at_least_floor": 18})
        expected = {"original": (7, 4, 58), "matched": (39, 21, 36)}
        for a, (raw, rev, both) in expected.items():
            score = result["comparisons"][a]
            self.assertEqual(score["sign_at_zero"]["reversed"], raw)
            resolved = score["sign_at_science_floor"]["stock"]
            self.assertEqual((resolved["reversed"], resolved["both_resolved"]), (rev, both))


if __name__ == "__main__":
    unittest.main()
