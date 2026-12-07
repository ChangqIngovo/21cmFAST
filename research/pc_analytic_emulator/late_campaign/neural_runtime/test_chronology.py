import unittest
import numpy as np
from .chronology import _geometry, arrival_features


class AngularArrivalTest(unittest.TestCase):
    def test_one_partially_cleared_donor(self):
        n=8
        cap=np.ones((n,n,n));src=np.zeros_like(cap);onset=np.ones_like(cap)
        pos=np.array([3,4,3]);src[tuple(pos)]=2.;onset[tuple(pos)]=.5
        idx=np.arange(n**3)
        base, features = arrival_features(src,cap,onset,idx,threads=1)
        start,offsets,weights,*_ = _geometry(n)
        expected=np.zeros_like(cap)
        for d,w in enumerate(weights):
            target=tuple((pos+offsets[start[d]])%n)
            expected[target]+=w
        np.testing.assert_allclose(features[:,0],expected.ravel(),rtol=0.,atol=2.e-15)
        np.testing.assert_array_equal(features[:,1],np.zeros(n**3))
        np.testing.assert_allclose(base,(1.-src-expected).ravel(),atol=2.e-15)

    def test_sparse_matches_dense_across_thread_counts(self):
        gen=np.random.default_rng(74)
        s=gen.uniform(.0,2.,(8,)*3)
        c=gen.uniform(.5,1.5,s.shape)
        t=gen.uniform(0,1,s.shape);t[s<c]=1.
        dense=np.arange(s.size); subset=dense[::7]
        a, b=arrival_features(s,c,t,dense,threads=1)
        sa,sb=arrival_features(s,c,t,subset,threads=2)
        np.testing.assert_array_equal(a[subset],sa)
        np.testing.assert_array_equal(b[subset],sb)
        with self.assertRaises(ValueError):
            arrival_features(s,c,t,subset[::-1])
        self.assertLessEqual(_geometry(128)[-1],96)
