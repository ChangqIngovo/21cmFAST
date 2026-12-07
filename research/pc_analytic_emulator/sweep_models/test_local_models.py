"""Check learned neutral-fraction residuals and periodic deployment of all local heads."""
import json
import unittest
import numpy as np
from scipy.ndimage import gaussian_filter

from . import local_models


def coeval(seed):
    rng = np.random.default_rng(seed)
    shape = (10,) * 3
    density = rng.uniform(.8, 1.2, shape)
    es = rng.uniform(.1, .9, shape)
    source = .2 * density
    base = .08 + .17 * es
    target = base + .06 * (gaussian_filter(es, .8, mode="wrap") - es)
    return source, density, es, base, target, 6.5, 96.


class LocalRegressionTests(unittest.TestCase):
    def test_json_inference_on_a_new_realization(self):
        train = [coeval(seed) for seed in (1101, 1102, 1103)]
        source, density, es, base, teacher, z, box = coeval(1141)
        mass = np.sum(density * teacher) / density.sum()
        for variant in local_models.variants():
            with self.subTest(variant=variant):
                model = local_models.fit(iter(train), variant)
                weights = json.loads(json.dumps(model, allow_nan=False))
                prediction = local_models.raw(weights, source, density, es, base, z, box, mass)
                self.assertLess(np.abs(prediction - teacher).mean(), np.abs(base - teacher).mean())
                fields = [np.roll(f, 3, axis=1) for f in (source, density, es, base)]
                translated = local_models.raw(weights, *fields, z, box, mass)
                np.testing.assert_allclose(translated, np.roll(prediction, 3, axis=1),
                                           rtol=1.e-6, atol=1.e-6)


if __name__ == "__main__":
    unittest.main()
