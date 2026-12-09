"""Minibatch weighted ReLU training for clusters without weighted MLPRegressor."""

import itertools

import numpy as np


def _batch(x, y, weight, kernels, biases, alpha):
    """Half weighted squared error with L2 on kernels, and its derivatives."""
    activations = [x]
    for kernel, bias in zip(kernels[:-1], biases[:-1], strict=True):
        activations.append(np.maximum(activations[-1] @ kernel + bias, 0.0))
    residual = (activations[-1] @ kernels[-1] + biases[-1]) - y[:, None]
    total = weight.sum()
    penalty = sum(k.ravel().dot(k.ravel()) for k in kernels)
    loss = 0.5 * (weight.dot(np.square(residual[:, 0])) + alpha * penalty) / total
    derivative = residual * weight[:, None]
    kernel_grads, bias_grads = [], []
    for layer in reversed(range(len(kernels))):
        kernel_grads.append(
            (activations[layer].T @ derivative + alpha * kernels[layer]) / total
        )
        bias_grads.append(derivative.sum(axis=0) / total)
        if layer:
            derivative = (derivative @ kernels[layer].T) * (activations[layer] > 0)
    return float(loss), kernel_grads[::-1] + bias_grads[::-1]


def fit_weighted_relu(
    x,
    y,
    weight,
    *,
    hidden_layer_sizes,
    alpha,
    batch_size,
    learning_rate_init,
    random_state,
    max_iter,
    tol,
    n_iter_no_change,
    activation="relu",
    early_stopping=False,
):
    """Return kernels and biases of a scalar weighted ReLU regressor.

    Uses Glorot-uniform initial weights and biases, shuffled minibatches, and
    the bias-corrected Adam step with epsilon applied to the uncorrected second
    moment. The stopping criterion tracks the regularized training loss.
    """
    x = np.asarray(x)
    dtype = np.float64 if x.dtype == np.float64 else np.float32
    x, y, weight = (np.asarray(v, dtype=dtype) for v in (x, y, weight))
    if (
        x.ndim != 2
        or min(x.shape) < 1
        or y.shape != (len(x),)
        or weight.shape != y.shape
        or not all(np.isfinite(v).all() for v in (x, y, weight))
        or (weight < 0).any()
        or not (weight > 0).any()
    ):
        raise ValueError(
            "Expected aligned finite inputs and nonnegative sample weights"
        )
    if activation != "relu" or early_stopping:
        raise ValueError("This backend trains a ReLU regressor using training loss")
    if (
        not all(
            isinstance(k, (int, np.integer)) and k >= 1
            for k in (*hidden_layer_sizes, batch_size, max_iter, n_iter_no_change)
        )
        or not np.isfinite([alpha, tol, learning_rate_init]).all()
        or min(alpha, tol) < 0
        or learning_rate_init <= 0
    ):
        raise ValueError("Invalid training schedule or hidden layer widths")
    rng = np.random.RandomState(random_state)
    widths = (x.shape[1], *hidden_layer_sizes, 1)
    kernels, biases = [], []
    for left, right in itertools.pairwise(widths):
        bound = np.sqrt(6.0 / (left + right))
        kernels.append(rng.uniform(-bound, bound, (left, right)).astype(dtype))
        biases.append(rng.uniform(-bound, bound, right).astype(dtype))
    params = kernels + biases
    first, second = ([np.zeros_like(p) for p in params] for _ in range(2))
    indices = np.arange(len(x))
    best = np.inf
    stale = iteration = 0
    for _ in range(max_iter):
        rng.shuffle(indices)
        epoch_loss = 0.0
        trained_rows = 0
        for start in range(0, len(x), batch_size):
            ix = indices[start : start + batch_size]
            weights = weight[ix]
            if not (weights > 0).any():
                continue
            loss, gradients = _batch(x[ix], y[ix], weights, kernels, biases, alpha)
            if not np.isfinite(loss):
                raise FloatingPointError("Nonfinite weighted neural training loss")
            epoch_loss += len(ix) * loss
            trained_rows += len(ix)
            iteration += 1
            step = (
                learning_rate_init
                * np.sqrt(1 - 0.999**iteration)
                / (1 - 0.9**iteration)
            )
            for p, m, v, g in zip(params, first, second, gradients, strict=True):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g**2
                p -= step * m / (np.sqrt(v) + 1e-8)
        epoch_loss /= trained_rows
        stale = stale + 1 if epoch_loss > best - tol else 0
        best = min(best, epoch_loss)
        if stale > n_iter_no_change:
            break
    if not all(np.isfinite(p).all() for p in params):
        raise FloatingPointError("Nonfinite weighted neural parameters")
    return kernels, biases
