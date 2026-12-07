import json
import unittest
from pathlib import Path
import numpy as np
from .network import _geometry, _stencils, encode, predict, readout
from research.pc_analytic_emulator.late_candidate import local_bound


class TestDoseNetwork(unittest.TestCase):
    def test_restrict_geometry(self):
        starts,ofs,bands,w=_stencils(16)
        self.assertEqual(len(starts),97)
        np.testing.assert_array_equal(bands[starts[:-1]],0)
        self.assertEqual(int(bands.max()),4)
        np.testing.assert_allclose(w.sum(),1.)

    def test_zero_source(self):
        c=np.ones((16,)*3)
        y,d=encode(np.zeros_like(c),c,7.,box=64.)
        self.assertTrue(d)
        np.testing.assert_array_equal(y,np.ones_like(c))

    def test_charge_and_bounds(self):
        rng=np.random.default_rng(73);c=np.ones((16,)*3);s=rng.uniform(.1,2.5,size=c.shape)
        p=np.maximum(0.,1.-s/c)*.8
        model=json.loads(Path(__file__).with_name("l64_model.json").read_text())
        y,r=readout(model,p,s,c,7.,box=64.)
        self.assertGreaterEqual(r,0.)
        self.assertTrue(np.all((y>=0)&(y<=local_bound(s,c,7.,64.))))
        self.assertLess(abs(s.sum()-np.sum(c*(1.-y))-r)/s.sum(),1e-12)
