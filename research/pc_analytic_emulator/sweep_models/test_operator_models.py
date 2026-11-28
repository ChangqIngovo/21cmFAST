"""Regression tests for periodic Fourier operators and JSON-only inference."""
import json
import unittest
import numpy as np
from scipy.ndimage import gaussian_filter

from . import operator_models as op


class OperatorTests(unittest.TestCase):
    @staticmethod
    def case(seed):
        rng=np.random.default_rng(seed)
        n=12
        cap=rng.uniform(.7,1.3,(n,)*3)
        src=rng.uniform(.2,.6,(n,)*3)
        es=rng.uniform(0,1,(n,)*3)
        base=.05+.23*es
        # Continuous nonlocal shrinkage of the native excursion-set proxy.
        truth=base+.04*np.sqrt(base)*(gaussian_filter(es,1,mode="wrap")-es)
        return src,cap,es,base,truth,6.5,96.

    def test_frozen_weights_recover_nonlocal_residual_on_new_seed(self):
        train=[self.case(seed) for seed in (111,112,113)]
        src,cap,es,base,truth,z,box=self.case(415)
        for variant in op.variants():
            with self.subTest(variant=variant):
                model=json.loads(json.dumps(op.fit(iter(train),variant),allow_nan=False))
                pred=op.raw(model,src,cap,es,base,z,box,.1)
                self.assertTrue(np.isfinite(pred).all())
                self.assertLess(np.abs(pred-truth).mean(),np.abs(base-truth).mean())
                shifted=[np.roll(f,2,axis=1) for f in (src,cap,es,base)]
                r=op.raw(model,*shifted,z,box,.1)
                np.testing.assert_allclose(r,np.roll(pred,2,axis=1),atol=4e-6,rtol=1e-6)

    def test_spectral_adjoint_and_phase(self):
        rng=np.random.default_rng(133)
        n=9
        x,y=rng.normal(size=(2,n,n,n,3)).astype(np.float32)
        filters=op._radial_kernels(n,4.)
        a,b=op._radial_field(x,filters),op._radial_field(y,filters)
        for sx,sy in zip(a,b):
            self.assertAlmostEqual(float(np.sum(sx*y)),float(np.sum(x*sy)),delta=2e-5)
