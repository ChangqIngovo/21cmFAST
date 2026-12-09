"""Regression checks for the portable weighted temporal training backend."""

from inspect import signature
from warnings import catch_warnings, simplefilter

import numpy as np
import pytest

from .island_weighted_mlp import fit_weighted_relu


def _config(**kwargs):
    options = {
        "hidden_layer_sizes": (64, 32),
        "alpha": 0.08,
        "batch_size": 512,
        "learning_rate_init": 0.0016,
        "random_state": 86271,
        "max_iter": 65,
        "tol": 0.00004,
        "n_iter_no_change": 6,
    }
    return {**options, **kwargs}


def _predict(x, params):
    kernels, biases = params
    for kernel, bias in zip(kernels[:-1], biases[:-1], strict=True):
        x = np.maximum(x @ kernel + bias, 0)
    return (x @ kernels[-1] + biases[-1]).ravel()


def test_weighted_signed_regression_on_independent_inputs():
    """Use contradictory labels so weights alone determine the held-out sign."""
    rng = np.random.default_rng(253)
    x = rng.normal(size=(720, 4)).astype(np.float32)
    residual = x[:, 0] - 0.55 * np.maximum(x[:, 1], 0) + 0.3 * x[:, 2]
    labels = np.concatenate((residual[:480], -residual[:480]))
    sample_weight = np.repeat([9.0, 1.0], 480)
    rows = np.tile(x[:480], (2, 1))
    first = fit_weighted_relu(rows, labels, sample_weight, **_config())
    replay = fit_weighted_relu(rows, labels, sample_weight, **_config())
    truth = residual[480:] * 0.8
    prediction = _predict(x[480:], first)
    assert np.mean((prediction - truth) ** 2) < 0.06 * np.mean(truth**2)
    assert np.mean(np.sign(prediction) == np.sign(truth)) > 0.95
    np.testing.assert_array_equal(prediction, _predict(x[480:], replay))
    reversed_fit = fit_weighted_relu(rows, labels, sample_weight[::-1], **_config())
    assert np.mean((_predict(x[480:], reversed_fit) + truth) ** 2) < 0.06 * np.mean(
        truth**2
    )


def test_batched_fit_matches_weighted_sklearn():
    """Verify several weighted training epochs against the supported reference."""
    neural = pytest.importorskip("sklearn.neural_network")
    if "sample_weight" not in signature(neural.MLPRegressor.fit).parameters:
        pytest.skip("Installed comparison backend predates weighted MLP")
    rng = np.random.default_rng(558)
    x = rng.normal(size=(130, 8)).astype(np.float32)
    y = np.sin(x[:, :3]).sum(axis=1)
    weights = rng.uniform(0.2, 2, len(x)).astype(np.float32)
    config = _config(max_iter=4, batch_size=37)
    portable = fit_weighted_relu(x, y, weights, **config)
    with catch_warnings():
        simplefilter(
            "ignore",
            category=pytest.importorskip("sklearn.exceptions").ConvergenceWarning,
        )
        model = neural.MLPRegressor(**config).fit(x, y, sample_weight=weights)
    holdout = rng.normal(size=(41, x.shape[1])).astype(np.float32)
    np.testing.assert_allclose(
        _predict(holdout, portable), model.predict(holdout), rtol=5e-6, atol=5e-6
    )


def test_weight_domain_and_empty_minibatches():
    """Reject invalid sample weights and skip degenerate single-row batches."""
    x = np.arange(20, dtype=np.float32)[:, None]
    y = x[:, 0] * 0.1
    with pytest.raises(ValueError, match="weights"):
        fit_weighted_relu(x, y, -np.ones(len(x)), **_config())
    with pytest.raises(ValueError, match="weights"):
        fit_weighted_relu(x, y, np.zeros(len(x)), **_config())
    w = np.zeros(len(x))
    w[0] = 1.0
    params = fit_weighted_relu(x, y, w, **_config(max_iter=2, batch_size=1))
    assert np.isfinite(_predict(x, params)).all()


@pytest.mark.parametrize("legacy", [False, True])
def test_trajectory_fits_on_missing_or_unweighted_backend(monkeypatch, legacy):
    """The regular trajectory entry uses NumPy on both cluster configurations."""
    import sys
    from types import ModuleType

    from . import island_latent_trajectory as trajectory

    if legacy:
        upstream = ModuleType("sklearn.neural_network")

        class LegacyEstimator:
            def fit(self, x, y):
                raise AssertionError("Unweighted estimator should not be used")

        upstream.MLPRegressor = LegacyEstimator
    else:
        upstream = None
    monkeypatch.setitem(sys.modules, "sklearn.neural_network", upstream)
    rng = np.random.default_rng(2417)
    x = rng.normal(size=(80, 5)).astype(np.float32)
    y = x[:, 2] * 0.072
    model = trajectory._fit_model(x, y, np.ones(len(y)), 60)
    assert model["optimizer_backend"] == "numpy"
    held = rng.normal(size=(40, 5)).astype(np.float32)
    result = trajectory._prediction(model, held) / model["target_scale"]
    assert np.mean((held[:, 2] > 0) == (result > 0)) > 0.75
