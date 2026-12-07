import unittest
import numpy as np

from . import transport_models as models


class AngularEmulatorTest(unittest.TestCase):
    def test_shared_features_and_periodic_translation(self):
        rng=np.random.default_rng(411)
        rows=[]
        for seed in range(2):
            d=rng.uniform(.65,1.3,(10,10,10))
            s=rng.uniform(.2,1.55,d.shape)
            es=np.maximum(0,1.-s/d)
            base=.7*es
            truth=np.clip(base+.015*base*(np.roll(s,1,axis=1)-s.mean()),0,es)
            rows.append((s,d,es,base,truth,6.5,256.))
        names=("column_ridge","column_relu","exposure_ridge")
        fitted=models.fit_many(rows,names)
        s,d,es,b,_,z,L=rows[0]
        shared=models.prepare(s,d,es,b,z,L,fitted.values())
        roll=lambda a: np.roll(a,1,axis=2)
        for name in names:
            model=fitted[name]
            found=models.raw_from(model,shared)
            direct=models.raw(model,s,d,es,b,z,L,.1)
            np.testing.assert_allclose(found,direct,atol=3.e-11)
            translated=models.raw(model,roll(s),roll(d),roll(es),roll(b),z,L,.1)
            np.testing.assert_allclose(roll(found),translated,atol=3.e-7)
