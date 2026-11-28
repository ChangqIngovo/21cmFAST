"""Tests for physically bounded neutral-island membership prediction."""
import json
import unittest
import numpy as np

from . import phase


class PhaseTests(unittest.TestCase):
    def test_feasible_mask_survives_neutral_complement_and_preserves_mass(self):
        rng=np.random.default_rng(926)
        shape=(8,8,8)
        density=rng.uniform(.5,1.5,shape)
        mob=rng.uniform(.1,1,shape)
        upper=rng.uniform(.7,1,shape)
        raw=rng.uniform(0,1,shape)
        mask=rng.random(shape)<.2
        target=.35
        x=phase.project_mask(raw,mask,density,mob,upper,target)
        saved=1.-(1.-x)
        self.assertTrue(np.array_equal(saved>=.5,mask))
        self.assertTrue(np.all((x>=0)&(x<=upper)))
        self.assertAlmostEqual(np.average(saved,weights=density),target,places=13)

    def test_incompatible_mask_can_release_both_types(self):
        rng=np.random.default_rng(346)
        raw=rng.random((9,9,9))
        rho=np.ones_like(raw)
        upper=np.ones_like(raw)
        upper[:2]=.3
        for mask,target in ((np.ones_like(raw,dtype=bool),.03),(np.zeros_like(raw,dtype=bool),.79)):
            out=phase.project_mask(raw,mask,rho,rho,upper,target)
            self.assertTrue(np.all(out[:2]<=.3))
            self.assertTrue(np.all(out>=0))
            self.assertAlmostEqual(out.mean(),target,places=12)
            self.assertTrue(np.any((out>=.5)!=mask))
            shift=lambda a:np.roll(a,3,axis=2)
            compare=phase.project_mask(shift(raw),shift(mask),rho,rho,shift(upper),target)
            np.testing.assert_allclose(compare,shift(out),atol=1e-14,rtol=0)

    def test_empty_mask_still_reaches_endpoint(self):
        one=np.ones((3,3,3))
        out=phase.project_mask(one,np.ones_like(one,dtype=bool),one,one,one,0.)
        self.assertEqual(np.sum(out),0.)

    def test_learned_native_class_boundary_generalizes(self):
        def field(seed):
            rng=np.random.default_rng(seed)
            cap=rng.uniform(.8,1.2,(10,10,10)); source=rng.uniform(.1,2.,cap.shape)
            es=rng.random(cap.shape)
            base=np.where(es>.75, .5+.12*(source-1), .03*rng.random(cap.shape))
            truth=np.clip(base+.10*(es-.5),0,1)
            return source,cap,es,base,truth,6.5,80.
        trained=phase.fit(field(s) for s in (11,22,33,44))
        model=json.loads(json.dumps(trained,allow_nan=False))
        source,cap,es,b,t,z,L=field(55)
        estimate=phase.mask(model,source,cap,es,b,z,L)
        self.assertLess(np.count_nonzero(estimate!=(t>=.5)),np.count_nonzero((b>=.5)!=(t>=.5)))
