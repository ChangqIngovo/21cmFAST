import numpy as np
from research.pc_analytic_emulator.late_campaign.neural_runtime import encoder
from . import sparse, transport


def test_sparse_matches_dense_angular_features():
    rng=np.random.default_rng(45)
    shape=(16,)*3
    c=.5+rng.random(shape)
    s=rng.uniform(0.,2.,shape)
    onset=rng.uniform(0.,1.,shape)
    onset[onset>.9]=1.
    _,descriptors=sparse.describe(s,c,onset,threshold=0.,threads=1)
    _,near,far,_,_=encoder.exposure_features(s,c,depth=1,onset=onset,threads=1)
    np.testing.assert_allclose(descriptors[...,0],near,rtol=1e-12,atol=1e-13)
    np.testing.assert_allclose(descriptors[...,1],far,rtol=1e-12,atol=1e-13)


def test_fit_and_readout_use_independent_inventory_and_preserve_bounds():
    rng=np.random.default_rng(6)
    c=1.+rng.random((8,)*3); s=c*rng.uniform(.9,1.8,c.shape)
    upper=rng.uniform(.1,.9,c.shape)
    p=.5*upper
    model=transport.fit_precomputed([(p,c,7.,upper,p)],box_len=64.)
    pred,reserve=transport.readout(model,p,s,c,7.,upper,box_len=64.)
    np.testing.assert_allclose(pred,p,atol=1.e-14)
    assert abs(reserve+np.sum(c*(1.-pred))-s.sum())<s.sum()*1.e-14
    cap=np.ones_like(c);s=np.ones_like(c);p=np.zeros_like(c)
    pred,reserve=transport.readout(model,p,s,cap,6.,p,box_len=64.)
    assert reserve==0. and np.all(pred==0.)


def test_compact_features_are_consistent_across_threads():
    rng=np.random.default_rng(16)
    c=np.exp(.4*rng.normal(size=(8,)*3))
    s=np.exp(.65*rng.normal(size=c.shape)-.3)
    t=np.minimum(1.,c/s)
    a,ea=transport.compact(s,c,t,layers=3,threads=1)
    b,eb=transport.compact(s,c,t,layers=3,threads=2)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(ea,eb,rtol=1e-12)


def test_projection_retains_strict_high_neutral_mask_when_feasible():
    from .core_projection import preserve_mask
    p=np.array([0.,.2,.7,.899,.901,.93,.96,1.]).reshape((2,2,2))
    c=np.linspace(.7,1.3,p.size).reshape(p.shape)
    upper=np.ones_like(c)
    for target in (.58,.7):
        y, feasible=preserve_mask(p,c,target,upper)
        assert feasible
        np.testing.assert_allclose(np.average(y,weights=c),target,atol=1.e-14)
        np.testing.assert_array_equal(y>.9,p>.9)
    y, feasible=preserve_mask(p,c,0.,upper)
    assert not feasible and np.all(y==0.)
