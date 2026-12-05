import json
import unittest
import numpy as np

from . import run, sparse


class SparseLearnedOpacity(unittest.TestCase):
    def test_matches_frozen_packed_law(self):
        model=json.loads((run.HERE/"model.json").read_text())
        for seed,n,z in ((119,8,6.1),(3701,16,13.),(3347,8,20.)):
            rng=np.random.default_rng(seed)
            capacity=rng.uniform(.7,1.4,(n,)*3)
            source=rng.gamma(1.,.25*(20./z)**1.1,capacity.shape)
            if seed==3347:
                source*=.03
            predicted,reserve,audit=sparse.predict(model,source,capacity,z,box=n*2.)
            expected,expected_reserve,_=run.predict(model,source,capacity,z,box=n*2.,threads=1)
            self.assertLess(np.max(abs(predicted-expected)),1.e-12)
            self.assertLess(abs(reserve-expected_reserve),1.e-12*source.sum())
            self.assertEqual(audit["local"],seed==3347)
