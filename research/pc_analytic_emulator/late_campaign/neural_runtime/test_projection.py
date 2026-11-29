import unittest

import numpy as np

from .projection import project


class TestInventoryProjection(unittest.TestCase):
    def test_budget_bounds_sparse_support_and_endpoints(self):
        c = np.array([1., 2., 3., 4.])
        u = np.array([0., .5, .9, .8])
        r = np.array([0., .1, 0., .6])
        for q in (0., .04, .25, .5, np.average(u, weights=c)):
            out = project(r, c, q, u)
            self.assertAlmostEqual(np.average(out, weights=c), q, places=14)
            self.assertTrue(np.all((0 <= out) & (out <= u)))
            if q <= .25:
                self.assertEqual(out[2], 0.)
        with self.assertRaises(ValueError):
            project(r, c, .95, u)

    def test_implicit_adjoint_at_fixed_budget(self):
        rng = np.random.default_rng(112)
        c = rng.uniform(.2, 2., (4,4))
        u = rng.uniform(.5, .95, c.shape)
        r = u*rng.uniform(.05,.95,c.shape)
        up, step = rng.normal(size=c.shape), rng.normal(size=c.shape)
        q = .2
        _, vjp = project(r, c, q, u, return_vjp=True)
        a = project(r + 1.e-6*step, c, q, u)
        b = project(r - 1.e-6*step, c, q, u)
        self.assertAlmostEqual(np.sum(up*(a-b))/2.e-6, np.sum(vjp(up)*step), places=7)
        np.testing.assert_allclose(vjp(c), 0., atol=1.e-13)
