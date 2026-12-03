import unittest
import numpy as np

from . import survival


class TailTests(unittest.TestCase):
    def test_negative_margins_are_empty(self):
        x=np.array([[-.03],[-.04]])
        fit={'indices':[0],'coefficients':[1.]}
        field=survival.raw(fit,(np.array([1,4]),x,np.ones(2)),(2,2,2))
        np.testing.assert_array_equal(field,0.)

    def test_positive_field_respects_local_capacity(self):
        x=np.array([[.6],[1.3]])
        fit={'indices':[0],'coefficients':[1.]}
        field=survival.raw(fit,(np.array([2,7]),x,np.array([.8,.43])),(2,2,2))
        self.assertEqual(field.ravel()[2],.6)
        self.assertEqual(field.ravel()[7],.43)

    def test_monotone_maximum_handles_crossing_and_saturation(self):
        models={'indices':[0],'coefficients':[1.]}
        examples=[(np.array([[m]]),np.ones(1),y) for m,y in ((-.4,0),(-.1,0),(.2,.15),(.3,.11),(.7,.72))]
        fit=survival.fit_maximum(models,examples)
        self.assertTrue(np.all(np.diff(fit['peaks'])>=0))
        self.assertEqual(fit['peaks'][0],0.)

    def test_outputs_close_photon_ledger(self):
        a=np.ones((2,2,2))
        s=1.4*a
        neutral=np.zeros_like(s)
        neutral[0,0,0]=.53
        fields=survival.terminal_result({'source':s,'capacity':a},{},neutral)
        self.assertLess(abs(fields['predicted_unabsorbed_photons']-(s.sum()-np.sum(a*fields['xHII']))),1e-14)
        np.testing.assert_allclose(fields['xHI'],neutral)


if __name__=='__main__':unittest.main()
