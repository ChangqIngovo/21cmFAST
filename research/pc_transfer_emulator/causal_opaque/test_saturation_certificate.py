import json
from pathlib import Path
import unittest

import numpy as np

from .run import predict
from .saturation_certificate import certify, prediction


class EndpointCertificate(unittest.TestCase):
    def test_neighbour_only_sources_match_full_frozen_model(self):
        c=np.ones((8,)*3,dtype=float)
        i,j,k=np.indices(c.shape)
        s=np.where((i+j+k)%2, 4., 0.)
        model=json.loads((Path(__file__).resolve().parents[1]/"validated/l64_model.json").read_text())
        result,proof,bound=prediction(s,c,3.,16.,model,threads=1)
        self.assertTrue(proof["certified"])
        self.assertLessEqual(int(bound.max()),32)
        y,reserve,front,_=predict(model,s,c,3.,box=16.,backend="packed",threads=1)
        self.assertFalse(front.any())
        np.testing.assert_array_equal(result[0],y)
        self.assertEqual(reserve,result[1])

    def test_retires_uncertain_equal_inventory_without_a_positive_certificate(self):
        cube=np.ones((8,)*3)
        bounds,report=certify(cube,cube,threads=1)
        self.assertFalse(report["certified"])
        self.assertTrue(np.all(bounds==33))
        _,short=certify(.9*cube,cube,threads=1)
        self.assertFalse(short["certified"])
        self.assertEqual(short["reason"],"insufficient_input_photons")
