import unittest

import numpy as np

from . import spatial


def cube(seed, n=12):
    rng = np.random.default_rng(seed)
    native = rng.uniform(0., 1., (n,)*3)
    upper = np.ones_like(native)
    capacity = np.ones_like(native)
    source = .2 + .3*native
    # Half the pockets are on the wrong side of the parent threshold. Neutral
    # material follows a continuous correction correlated with the native field.
    parent = np.where(rng.random(native.shape) < .5, .87, .92)
    truth = np.clip(parent + .28*(native-.5), 0., upper)
    return native, source, capacity, 6.25, upper, parent, truth


class SpatialResidual(unittest.TestCase):
    def test_learns_spatial_order_and_preserves_inventory(self):
        train = [spatial.observe(*cube(seed)) for seed in range(5)]
        model = spatial.fit(train, epochs=16)
        x, s, c, z, u, parent, truth = cube(701)
        target = np.average(parent, weights=c)
        result = spatial.predict(model, x, s, c, z, u, parent, target)
        self.assertLess(np.mean(abs(result-truth)), np.mean(abs(parent-truth)))
        self.assertLess(np.sum((result <= .9) & (truth > .9)),
                        np.sum((parent <= .9) & (truth > .9)))
        self.assertLess(np.sum((result > .9) & (truth <= .9)),
                        np.sum((parent > .9) & (truth <= .9)))
        self.assertAlmostEqual(np.average(result, weights=c), target, places=14)
        # Perturbing the periodic origin should just shift the resulting field.
        shift = lambda a: np.roll(a, (3, 1), axis=(0, 2))
        shifted = spatial.predict(model, shift(x), shift(s), shift(c), z, shift(u), shift(parent), target)
        np.testing.assert_allclose(shifted, shift(result), atol=1.e-14)

    def test_allocation_respects_upper_and_both_endpoints(self):
        x, s, c, z, u, b, t = cube(91)
        c = .4+2.*x
        u = np.where(x < .3, 0., .4*x+.6)
        b, t = np.minimum(b, u), np.minimum(t, u)
        a = spatial.observe(x, s, c, z, u, b, t)
        model = spatial.fit([a], epochs=1)
        qmax = np.average(u, weights=c)
        for q in (0., .7*qmax, qmax):
            out = spatial.predict(model, x, s, c, z, u, b, q)
            self.assertTrue(np.all((out >= 0.) & (out <= u)))
            self.assertAlmostEqual(np.average(out, weights=c), q, places=14)
        with self.assertRaises(ValueError):
            spatial.predict(model, x, s, c, z, u, b, 1.1*qmax)

    def test_tiny_inventory_cannot_spread_over_empty_regions(self):
        x = np.zeros((10,)*3)
        c = np.ones_like(x)
        s, u, b = c.copy(), c.copy(), x.copy()
        x[3,3,3] = .8
        b[3,3,3] = 1.e-7
        target = np.average(b, weights=c)
        r = spatial.observe(x, s, c, 6., u, b, b)
        model = spatial.fit([r], epochs=1)
        # Force the most negative/positive possible readout to exercise the branch
        # where projecting the raw proposal alone would reopen exhausted cells.
        for offset in (-100., 100.):
            model["params"][-1] = [offset]
            out = spatial.predict(model, x, s, c, 6., u, b, target)
            supported = np.zeros_like(b, dtype=bool)
            supported[2:5,2:5,2:5] = True
            self.assertTrue(np.all(out[~supported] == 0.))
            self.assertAlmostEqual(np.average(out, weights=c), target, delta=1.e-22)

    def test_rare_cell_sampling_and_population_weights(self):
        x,s,c,z,u,b,t = cube(304, n=20)
        b.fill(.2)
        t.fill(.2)
        t.flat[23] = .97
        b.flat[7000] = .98
        r = spatial.observe(x, s, c, z, u, b, t)
        self.assertLess(r.base.size, 4096)
        self.assertAlmostEqual(np.average(r.base, weights=r.atoms), b.mean(), places=13)
        self.assertAlmostEqual(r.weight.sum(), 1., places=14)
        fn = (r.base <= .9) & (r.truth > .9)
        fp = (r.base > .9) & (r.truth <= .9)
        self.assertEqual((fn.sum(), fp.sum()), (1, 1))
        self.assertGreater(r.weight[fn].sum(), .09)
        self.assertGreater(r.weight[fp].sum(), .09)


if __name__ == "__main__":
    unittest.main()
