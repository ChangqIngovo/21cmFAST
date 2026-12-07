import numpy as np

from .run import DIM, HERE, _band, predict
import json


def test_native_endpoint_and_shell_ratio():
    n=DIM
    s=np.full((n,)*3,.1)
    c=np.ones_like(s)
    m=json.loads((HERE/"l64_model.json").read_text())
    y,r,d=predict(m,s,c,20.)
    assert d and r==0. and np.allclose(y,.9)
    coord=np.indices(c.shape)
    t=.45+.09*np.sin(2*np.pi*coord[0]/n)+.05*np.cos(4*np.pi*coord[1]/n)
    for cutoff in (2.,8.):
        band=_band(1.1*t,t,c,cutoff)
        assert np.isclose(band["raw"],.21) and band["normalized"]<1.e-12
