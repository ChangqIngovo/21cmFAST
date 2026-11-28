"""Held-out manufactured shape, translation equivariance, constraints, tiny budgets."""
import json
import unittest
import numpy as np
from scipy.ndimage import gaussian_filter
from research.pc_analytic_emulator.late_neutral import SpatialFit, redistribute


def example(seed, n=24):
    rng = np.random.default_rng(seed)
    shape=(n,n,n)
    d = np.exp(.3*rng.normal(size=shape))
    local = gaussian_filter(rng.normal(size=shape),.8,mode="wrap")
    src = d*np.exp(local)
    es = np.clip(.25 + .1*rng.normal(size=shape),0,1)
    base = np.clip(.21 + .06*rng.normal(size=shape),.002,.95)
    # Smooth ionization deficit in units of cMpc, independent of held-out seed.
    m = np.sqrt(base*(1-base)) + .01*gaussian_filter(base,4/(256/n),mode="wrap") + 1.e-5
    feature = gaussian_filter(es*d,16/(256/n),mode="wrap") / gaussian_filter(d,16/(256/n),mode="wrap")
    f = .35*(feature-es)+.10*(src-d)/(src+d)
    f -= np.sum(d*m*f)/np.sum(d*m)
    teacher = np.clip(base+m*f,0,1)
    return src,d,es,base,teacher


class TestSpatial(unittest.TestCase):
    def test_independent_realizations(self):
        fit=SpatialFit()
        for seed in (5, 11, 12):
            fit.add(*example(seed),256.)
        params=json.loads(json.dumps(fit.fit(ridge=1e-5)))
        src,d,es,x,label=example(777)
        predict=lambda src,d,es,x: redistribute(params,src,d,es,x,256.,target_neutral_mass=np.sum(d*label)/d.sum())
        y=predict(src,d,es,x)
        assert np.mean(abs(y-label)) < .04*np.mean(abs(x-label))
        assert abs(np.sum(d*y)/np.sum(d)-np.sum(d*label)/d.sum()) < 2.e-15
        # All maps and the target mass move together under a periodic translation.
        roll=lambda a:np.roll(a,3,axis=0)
        yp=redistribute(params,*map(roll,(src,d,es,x)),256.,target_neutral_mass=np.sum(d*label)/d.sum())
        np.testing.assert_allclose(yp,roll(y),rtol=0,atol=3.e-14)

    def test_feasibility_and_empty_baseline(self):
        src,d,es,x,teacher=example(18,n=12)
        fit=SpatialFit(); fit.add(src,d,es,x,teacher,256); p=fit.fit()
        upper=np.where(es<.2,0.,.9)
        for target in (0.,1e-17,.19,float(np.sum(upper*d)/np.sum(d))):
            y=redistribute(p,src,d,es,np.zeros_like(x),256.,target,upper)
            self.assertTrue(np.all((0<=y)&(y<=upper)))
            self.assertAlmostEqual(float(np.sum(d*y)/np.sum(d)),target,delta=2.e-15)
        with self.assertRaises(ValueError):
            redistribute(p,src,d,es,x,256.,.96,upper)


if __name__=="__main__":
    unittest.main()
