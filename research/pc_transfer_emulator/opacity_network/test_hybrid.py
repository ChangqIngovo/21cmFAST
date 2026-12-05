import json
import unittest
import numpy as np

from . import hybrid, run


class LearnedOpacityBatchSwitch(unittest.TestCase):
    def test_source_to_packed_handoff(self):
        model=json.loads((run.HERE/"model.json").read_text())
        rng=np.random.default_rng(159)
        cap=rng.uniform(.5,1.5,(8,)*3)
        source=rng.gamma(.75,1.5,cap.shape)
        for factor in (.6,1.,10.):
            photons=factor*source
            truth,reserve,_=run.predict(model,photons,cap,6.25,box=16.,threads=1)
            for prefix in (0,4,12,24,32,None):
                y,r,_=hybrid.predict(model,photons,cap,6.25,box=16.,threads=1,prefix=prefix)
                self.assertLess(np.max(abs(y-truth)),1.e-11)
                self.assertLess(abs(r-reserve)/photons.sum(),1.e-12)
