import unittest

import numpy as np

from . import arrival_readout as readout


class ArrivalReadoutTests(unittest.TestCase):
    def test_conservative_vjp_and_infeasible_fallback(self):
        rng = np.random.default_rng(320)
        shape = (4,4,4)
        cap = rng.uniform(.7,1.3,shape)
        upper = rng.uniform(.82,1.,shape)
        raw = upper * rng.uniform(.10,.85,shape)
        ix = np.array([0,3,5,12,14,37])
        share = np.array([1.,.35,.8,.5,1.,.4])
        value = upper.flat[ix]*.93
        anchor = ix,share,share*value
        direction = rng.normal(size=shape)
        g = rng.normal(size=shape)
        for target in (.45, .002, np.average(upper,weights=cap)-1.e-4, None):
            pred, grad = readout.distribute(raw,cap,target,upper,anchor,return_vjp=True)
            self.assertTrue(((pred>=0.)&(pred<=upper+2e-15)).all())
            if target is not None:
                self.assertAlmostEqual(np.average(pred,weights=cap),target,delta=2.e-14)
            if target==.45 or target is None:
                np.testing.assert_allclose(pred.flat[ix[share==1]],value[share==1],atol=2.e-15)
            def objective(eps):
                return np.sum(g*readout.distribute(raw+eps*direction,cap,target,upper,anchor))
            numerical = (objective(1.e-6)-objective(-1.e-6))/2.e-6
            self.assertAlmostEqual(np.sum(direction*grad(g)),numerical,delta=1.e-7)

    def test_continuous_readout_fit(self):
        rng = np.random.default_rng(15)
        design = rng.normal(0.,.01,(64,8))
        weights = rng.uniform(-.3,.2,8)
        base = rng.uniform(.75,.9,64)
        truth = (base+design@weights).reshape(4,4,4)
        ix = np.arange(64)
        desc = ix,base,design,1.
        fitted = readout.fit([(desc,truth)])
        np.testing.assert_allclose(fitted,weights,rtol=8.e-4,atol=5.e-5)
        self.assertIsNone(readout.fit([(None,truth)]))
