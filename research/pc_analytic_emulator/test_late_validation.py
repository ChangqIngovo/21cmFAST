"""Sign, shell membership, endpoint, morphology and coverage regressions."""
import json
import unittest

import numpy as np

from .late_validation import score_snapshot, summarize_snapshots


class TestLateValidation(unittest.TestCase):
    def setUp(self):
        n = 32
        shape = (n,)*3
        self.ones = np.ones(shape)
        self.wave = np.cos(2*np.pi*np.arange(n)/n)[:, None, None] * self.ones

    def score(self, truth, pred):
        # Nonuniform density supplies measurable shell power even for uniform xHI.
        rng = np.random.default_rng(231)
        atoms = 1 + .05*rng.random(pred.shape)
        ions = 1-pred
        published = 1-ions
        source = atoms*ions
        return score_snapshot(source, atoms, truth, published, box_len=256.,
                              unabsorbed_photons=0., predicted_xHII=ions)

    def test_single_mode_phase_and_power(self):
        teacher = self.ones*.5 + .1*self.wave
        pred = self.ones*.5 - .09*self.wave
        s = score_snapshot(1-pred, self.ones, teacher, pred, box_len=256., unabsorbed_photons=0.)
        first=s["bands"]["previous_physical_band"]["shells"][0]
        self.assertEqual(first["modes"],18)
        self.assertAlmostEqual(first["signed_error"], -.19)
        self.assertAlmostEqual(first["cross_r"],-1)
        self.assertFalse(s["checks"]["every_active_low_k_shell"])
        self.assertIsNone(s["bands"]["previous_physical_band"]["shells"][-1]["signed_error"])
        self.assertGreater(s["phase_disagreement"],.8)
        json.dumps(s,allow_nan=False)

    def test_endpoint_does_not_pass_on_numerical_floor(self):
        z = self.ones*0.
        leaked = self.ones*1.e-9
        result = self.score(z, leaked)
        self.assertFalse(result["passed"])
        self.assertTrue(result["missed_saturation"])
        self.assertTrue(result["checks"]["photon_ledger"])
        self.assertTrue(result["checks"]["late_absolute_brightness"])
        self.assertTrue(self.score(leaked,z)["false_saturation"])
        incorrect_reservoir = score_snapshot(self.ones,self.ones,z,z,box_len=256.,unabsorbed_photons=2.)
        self.assertFalse(incorrect_reservoir["checks"]["photon_ledger"])

    def test_hard_case_coverage_and_spatial_regression(self):
        p = self.ones*.08 + self.wave*.04
        correct = self.score(p,p)
        sat = self.score(self.ones*0.,self.ones*0.)
        def rows(metric):
            return [dict(seed=7,redshift=6.5,baseline=correct,candidate=metric),
                    dict(seed=7,redshift=6.,baseline=sat,candidate=sat)]
        expected = {(7,6.),(7,6.5)}
        self.assertTrue(summarize_snapshots(rows(correct), expected_pairs=expected)["passed"])
        self.assertFalse(summarize_snapshots(rows(correct))["passed"])
        self.assertFalse(summarize_snapshots(rows(correct)[:1], expected_pairs=expected)["passed"])
        self.assertFalse(summarize_snapshots(rows(correct)[1:], expected_pairs={(7,6.)})["passed"])
        self.assertFalse(summarize_snapshots([], expected_pairs=[])["passed"])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            summarize_snapshots(rows(correct)*2,expected_pairs=expected)
        bad = self.score(p,p + .001*self.wave)
        report = summarize_snapshots(rows(bad),expected_pairs=expected)
        self.assertFalse(report["late_structure_by_seed"]["7"]["passed"])
        json.dumps(report,allow_nan=False)


if __name__ == "__main__":
    unittest.main()
