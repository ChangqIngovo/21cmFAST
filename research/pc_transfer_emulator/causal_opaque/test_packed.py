import json
import unittest

import numpy as np

from . import packed, sparse_backend
from .run import predict
from research.pc_transfer_emulator.validated import run as validated


class OpaqueBackendTests(unittest.TestCase):
    def test_oriented_donors_and_periodic_boundary(self):
        rng = np.random.default_rng(187)
        c = rng.uniform(.3, 2., (8,)*3)
        s = rng.uniform(0., .9, c.shape)
        s[0,7,1] = 38.
        s[7,2,0] = 95.
        s[np.argwhere(s < .05)[:,0], 3, 2] = 0.
        front, reserve, ledger = sparse_backend.features(s,c)
        reference, inventory, residual = packed.features(s,c,2)
        np.testing.assert_allclose(front, reference, atol=1.e-13, rtol=0.)
        self.assertAlmostEqual(reserve, inventory, places=11)
        self.assertLess(max(abs(ledger),abs(residual)),1.e-12)
        model=json.loads((validated.HERE/"l64_model.json").read_text())
        prediction,reserve,_,_ = predict(model,s,c,6.25,box=16.,backend="packed",threads=2)
        self.assertTrue(np.all((prediction>=0.) & (prediction<=1.)))
        self.assertLess(abs(s.sum()-np.sum((1.-prediction)*c)-reserve),1.e-12*s.sum())
