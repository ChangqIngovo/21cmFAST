import json
import unittest

import numpy as np

from research.pc_analytic_emulator.late_campaign.island_runtime import residual_amplitude as amplitude


class AmplitudeTest(unittest.TestCase):
    def test_recovers_compressed_peaks_at_fixed_budget(self):
        x = np.linspace(0., .87, 512).reshape((8, 8, 8))
        x[x < .6] = 0.
        c = np.ones_like(x)
        truth = x + .07 * (x / .87)**7
        model = amplitude.fit([(x, x, c, truth, x)])
        shuffled = np.random.default_rng(11).permutation(x.ravel()).reshape(x.shape)
        pred = amplitude.predict(json.loads(json.dumps(model)), shuffled, shuffled,
                                 c, shuffled, shuffled.mean())
        self.assertAlmostEqual(float(pred.mean()), shuffled.mean(), places=14)
        self.assertGreater(float(pred.max()), .9)
        self.assertTrue(np.all(pred[shuffled == 0.] == 0.))
        self.assertTrue(np.all(np.diff(pred.ravel()[np.argsort(shuffled, axis=None)]) >= -1e-14))
        self.assertLess(np.max(np.abs(pred - shuffled)), .12)

    def test_identity_tied_inputs_and_nonuniform_upper(self):
        x = np.array([0., 0., 0., .1, .4, .4, .8, .8]).reshape(2, 2, 2)
        c = np.full_like(x, 1.3)
        fit = amplitude.fit([(x, x, c, x, x)])
        out = amplitude.predict(fit, x, x, c, x, x.mean())
        np.testing.assert_allclose(out, x, atol=1e-14)
        upper = np.full_like(x, .9)
        upper[1, 1, 0] = .5
        out = amplitude.predict(fit, x, x, c, x, .23, upper=upper)
        self.assertAlmostEqual(np.average(out, weights=c), .23, places=14)
        self.assertTrue(np.all(out <= upper))
        np.testing.assert_array_equal(amplitude.predict(fit, x, x, c, x, 0.), np.zeros_like(x))
        with self.assertRaisesRegex(ValueError, "geometry"):
            amplitude.predict(fit, x[:1], x[:1], c[:1], x[:1], .23)


if __name__ == "__main__":
    unittest.main()
