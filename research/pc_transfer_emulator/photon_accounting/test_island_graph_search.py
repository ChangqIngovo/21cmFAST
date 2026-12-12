"""Projected field objective, architecture, and replay checks for the graph search."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from . import island_aperture_training as aperture
from . import island_graph_search as sweep


def _fields():
    rng = np.random.default_rng(939)
    shape = (6,) * 3
    rho = rng.uniform(0.25, 2.0, shape)
    u = rng.uniform(0.85, 1.0, shape)
    u[0, 0, 0] = 0.0
    y = u * rng.uniform(0.8, 0.999, shape)
    logits = rng.normal(2.0, 1.0, shape)
    return logits, u, rho, y


def _bce(p, y, positive=1.0):
    return -(positive * y * np.log(p) + (1 - y) * np.log1p(-p)).sum()


def _objective(logits, u, rho, y, t):
    x = sweep.projected._capped_odds(logits, u, rho, np.average(y, weights=rho))
    frac = np.divide(x, u, out=np.zeros_like(x), where=u > 0)
    d = x - y
    weights = 1 + t.emphasis * np.exp(-0.5 * ((y - 0.9) / 0.07) ** 2)
    weights /= weights[u > 0.001].sum()
    loss = (weights * np.hypot(d, t.huber)).sum()
    ok = u > 0
    loss -= (
        t.ce
        * (
            weights[ok] * (y[ok] * np.log(frac[ok]) + (u - y)[ok] * np.log1p(-frac[ok]))
        ).sum()
    )
    loss += t.spectrum * sweep.projected._spectrum(x, y, rho)[0] + t.volume * np.hypot(
        d.mean(), 0.0008
    )
    denom = (u > 0.85).sum()
    label = expit((y - 0.9) / 0.004)
    loss += t.mask * 0.025 * _bce(expit((x - 0.9) / 0.025), label) / denom
    p = expit((x - 0.9) / 0.02)
    isolated = p.copy()
    target = label.copy()
    for axis in range(3):
        for sign in (1, -1):
            isolated *= 1 - np.roll(p, sign, axis)
            target *= 1 - np.roll(label, sign, axis)
        # One orientation per edge, including cross-face links.
        loss += (
            t.topology
            * 0.02
            * _bce(p * np.roll(p, 1, axis), label * np.roll(label, 1, axis))
            / (3 * denom)
        )
    return loss + t.topology * 0.02 * _bce(isolated, target, t.positive) / denom


@pytest.mark.parametrize(
    "trial", [sweep.TRIALS[4], sweep.TOPOLOGY[3], sweep.TOPOLOGY[-1]]
)
def test_projected_gradient(trial):
    """Compare all contributions to a directional finite difference."""
    logits, u, rho, y = _fields()
    v = np.random.default_rng(9881).normal(size=y.shape)
    grad = sweep._gradient(logits, u, rho, y, trial)
    assert abs(grad.sum()) < 2e-14
    h = 1.0e-5
    diff = (
        _objective(logits + h * v, u, rho, y, trial)
        - _objective(logits - h * v, u, rho, y, trial)
    ) / (2 * h)
    np.testing.assert_allclose((grad * v).sum(), diff, atol=1.0e-9, rtol=1.0e-6)


def test_legacy_projection():
    """With classification disabled the control reproduces the existing objective."""
    args = _fields()
    t = replace(sweep.TRIALS[0], mask=0.0)
    old = aperture._loss_gradient(*args, t.spectrum, False)
    np.testing.assert_allclose(sweep._gradient(*args, t), old, atol=2.0e-16)
    assert not np.any(sweep._gradient(*args[:3], np.zeros_like(args[-1]), t))


def test_flat_crops_need_a_local_objective():
    """Reject Fourier or wrapped island losses on flattened training patches."""
    args = tuple(q.ravel() for q in _fields())
    trial = sweep.TOPOLOGY[-1]
    with pytest.raises(ValueError, match="Fourier"):
        sweep._gradient(*args, trial)
    local = replace(trial, spectrum=0)
    with pytest.raises(ValueError, match="island loss"):
        sweep._gradient(*args, local)

    def callback(x, y, positive):
        return np.zeros_like(x)

    np.testing.assert_allclose(
        sweep._gradient(*args, local, topology_fn=callback),
        sweep._gradient(*args, replace(local, topology=0)),
    )


def test_expansion_and_export():
    """Transplanting into a larger or axial model preserves the initial function."""
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    torch.manual_seed(412)
    start = sweep.base._torch_model("straight", 4).export()
    idx = torch.from_numpy(sweep.graph.neighbours(4).astype(np.int64))
    f = torch.randn((64, 24))
    original = sweep.graph._forward(
        f.numpy(), 4, sweep.graph.parameters(start), "straight"
    )
    for t in sweep.TRIALS:
        model = sweep._initialize(t, start)
        actual = model(f, idx).detach().numpy()
        deployed = sweep.graph._forward(
            f.numpy(), 4, sweep.graph.parameters(model.export()), t.kind
        )
        np.testing.assert_allclose(deployed, actual, atol=1.0e-6)
        if t.warm:
            np.testing.assert_allclose(original, actual, atol=1.0e-6)


def test_fixed_training_replay():
    """The stage seed determines optimizer order independently of other trials."""
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    trial = sweep.TRIALS[-2]
    logits, u, rho, y = _fields()
    f = np.random.default_rng(17).normal(size=(y.size, 24)).astype("f")
    rows = [
        {"f": f, "l": logits + i, "rho": rho, "u": u, "y": y, "k": k}
        for i, k in enumerate((16, 32))
    ]
    data = sweep._pack(rows)

    def replicate():
        net = sweep._initialize(trial, None)
        before = net.export()
        for i in range(2):
            sweep._train(trial, net, data, i, 5)
        assert before != net.export()
        return net.export()

    assert replicate() == replicate()


def test_cohorts():
    """All historical development seeds remain held out of the expanded cohort."""
    panels = sweep.PANELS
    ids = {case[0] for p in panels for case in sweep.score._cases(p).values()}
    seeds = set(sweep.pilot._training(sweep.EXPANDED))
    assert ids.isdisjoint(seeds)
    assert set(sweep.pilot._training(sweep.base.SPLITS)) < seeds
    trials = (*sweep.TRIALS, *sweep.TOPOLOGY)
    assert len({t.name for t in trials}) == len(trials)
    for trial in trials:
        assert sweep.Trial(**sweep._config(trial)) == trial
