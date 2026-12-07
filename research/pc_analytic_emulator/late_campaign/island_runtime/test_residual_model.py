import json
import unittest

import numpy as np

if __package__:
    from . import residual_model as model
else:
    import residual_model as model


class ResidualModelTest(unittest.TestCase):
    def test_budget_bounds_and_support(self):
        raw = np.array([0., .2, .8, 0.])
        cap = np.array([1., 2., 2., 1.])
        upper = np.array([1., .4, .9, 1.])
        for q in (0., 1.e-40, .1, .4, .55, .7):
            got = model.project_mass(raw, cap, q, upper=upper)
            assert np.all((got >= 0.) & (got <= upper))
            np.testing.assert_allclose(np.average(got, weights=cap), q, atol=0., rtol=5.e-14)
            if q <= .4:
                assert np.all(got[raw == 0.] == 0.)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            model.project_mass(raw, cap, .9, upper=upper)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            model.project_mass(raw, cap, .01, upper=upper * 0.)
        with self.assertRaisesRegex(ValueError, "capacity"):
            model.project_mass(raw, cap * 0., 0.)

    def test_signed_correction_learns_a_joint_target_and_wraps(self):
        rng = np.random.default_rng(810)
        def example():
            x = rng.uniform(.15, .85, (9, 9, 9))
            c = rng.uniform(.8, 1.2, x.shape)
            s = c * rng.uniform(.05, 1.35, x.shape)
            # Part of the native field is too ionized; another part is too neutral.
            y = x + .6 * (np.maximum(1. - s / c, 0.) - x)
            return x, s, c, y
        fitted = model.fit((example() for _ in range(3)), samples_per_snapshot=500)
        restored = json.loads(json.dumps(fitted))
        x, s, c, y = example()
        got = model.predict_raw(restored, x, s, c)
        assert np.mean(np.abs(y - got)) < .03 * np.mean(np.abs(y - x))
        assert np.any(got > x + .05) and np.any(got < x - .05)
        q = np.average(y, weights=c)
        pred = model.predict(restored, x, s, c, q, upper=np.ones_like(x))
        self.assertAlmostEqual(np.average(pred, weights=c), q, places=14)
        shifted = [np.roll(v, 2, axis=0) for v in (x, s, c)]
        np.testing.assert_allclose(np.roll(got, 2, axis=0), model.predict_raw(restored, *shifted), atol=1.e-12)

    def test_no_correction_and_schema_validation(self):
        x = np.full((4, 4, 4), .4)
        s = np.full_like(x, .8)
        c = np.ones_like(x)
        fit = model.fit([(x, s, c, x)])
        np.testing.assert_array_equal(model.predict_raw(fit, x, s, c), x)
        with self.assertRaisesRegex(ValueError, "grid geometry"):
            model.predict_raw(fit, x[:2], s[:2], c[:2])
        with self.assertRaisesRegex(ValueError, "teacher"):
            model.fit([(x, s, c, x + 1.)])


if __name__ == "__main__":
    unittest.main()
