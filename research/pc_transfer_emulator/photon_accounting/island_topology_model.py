"""Local singleton classification on top of a frozen 8L boundary model.

A singleton requires both a neutral centre and six non-neutral faces. The
joint likelihood uses a product of soft threshold probabilities as a loss
surrogate. Inference changes continuous xHI, then restores the frozen
inventory and applies the same source-only power guard as the parent.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import island_cached_model as calibration
from . import island_ordered_model as original
from . import island_refine_model as parent
from . import island_static_model as network
from .island_refine_context import _faces
from .island_star_loss import _derivative

SCHEMA = "ordered-topology-v1"
DUAL = ("starDual", "supportDual")
MODES = ("boundary38", "local384", "star384", *DUAL)
_TEMP = 0.01


def _window(x: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Allow isolated centres and attachment to one face, taper inside cores."""
    top2 = np.sort(x.ravel()[_faces(ids, len(x))], axis=0)[-2]
    return expit((0.93 - top2) / 0.014) * np.exp(
        -0.5 * ((x.ravel()[ids] - 0.9) / 0.065) ** 2
    )


def _late(z: np.ndarray, density: np.ndarray) -> tuple:
    """Recover the fraction of incoming rate switched on in the final dose.

    For early prefixes, integrated gain minus pre-final gain is J_early/32.
    For late ones the same difference is their entire gain. Undo the
    denominator floor in the stored gain fraction before differencing.
    """
    g = z[:, 6]
    late_gain = z[:, 31] * np.maximum(g, 1e-5 / density)
    rate = np.expm1(z[:, 33])
    early = 32 * (g - z[:, 32] - late_gain)
    late = np.clip(rate - early, 0, rate)
    valid = (late_gain > 0) & (late > 1e-7 * np.maximum(rate, 1))
    share = np.divide(late, rate, out=np.zeros_like(g), where=valid)
    remaining = np.divide(32 * late_gain, late, out=np.zeros_like(g), where=valid)
    return share, remaining.clip(0, 1)


def _features(state: dict, dual: bool) -> tuple:
    """Use only static, source-derived descriptors in the threshold band."""
    f = state[384]
    if f.features.shape != (len(f.ids), 34):
        raise ValueError("Expected 384-direction ordered features")
    eligible = (f.base.ravel()[f.ids] > 0.69) & (f.upper.ravel()[f.ids] > 0.9)
    ids = f.ids[eligible]
    z = f.features[eligible].astype(float)
    faces = _faces(ids, len(f.base))
    x = f.base.ravel()[ids]
    adj = f.base.ravel()[faces]
    top = np.sort(adj, axis=0)
    high, second = top[-1], top[-2]
    share, remaining = _late(z, f.density.ravel()[ids])
    # Incoming gain is zero for some fully shielded sites. Keep both the
    # absolute amount and the relative strength of the last exposure.
    cols = [
        z[:, (0, 2, 4, 6, 9, 10, 11, 12, 20, 21, 23, 28, 29, 30, 31, 32, 33)],
        share,
        remaining,
        z[:, 31] * z[:, 6],
        remaining * share,
        high,
        second,
        adj.mean(0),
        adj.std(0),
        np.minimum(adj[::2], adj[1::2]).max(0),
        np.tanh((high - 0.9) / 0.04),
        np.tanh((second - 0.9) / 0.04),
        (x - 0.9) * share,
        (high - x) * z[:, 31],
    ]
    if dual:
        other = state.get(96)
        if other is None or other.base.shape != f.base.shape:
            raise ValueError("Expected matched 96-direction input")
        diff = other.base.ravel()[ids] - x
        delta = other.base.ravel()[faces] - adj
        cols.extend(
            [
                diff,
                np.abs(diff),
                np.tanh(diff / 0.05),
                delta.mean(0),
                delta.std(0),
                np.max(other.base.ravel()[faces], axis=0) - high,
            ]
        )
    design = np.column_stack(cols)
    if not np.isfinite(design).all():
        raise ValueError("Nonfinite topology descriptors")
    return ids, design


def _joint(
    x: np.ndarray, groups: np.ndarray, frozen: np.ndarray, label: np.ndarray
) -> tuple:
    """Return temperature-scaled joint BCE and its gradient on shared cells."""
    values = np.concatenate((x, frozen))[groups]
    margins = (values - 0.9) / _TEMP
    margins[:, 1:] *= -1
    logq = -np.logaddexp(0, -margins).sum(1)
    loss = np.where(label, -logq, -np.log(-np.expm1(logq)))
    grad = _derivative(values, label, _TEMP)
    return _TEMP * loss.mean(), np.bincount(
        groups.ravel(), weights=grad.ravel(), minlength=len(x)
    )[: len(x)]


def _fit(samples: list, *, dual: bool, joint: bool) -> dict | None:
    """Fit a regularized logistic residual with an optional seven-cell term."""
    matrices, targets, indices, fixed, labels = [], [], [], [], []
    offset = 0
    for state, y in samples:
        f = state[384]
        if (
            y.shape != f.base.shape
            or not np.isfinite(y).all()
            or np.any((y < 0) | (y > 1))
        ):
            raise ValueError("Invalid training label")
        ids, z = _features(state, dual)
        x = f.base.ravel()[ids]
        # Training and prediction use the same neighbourhood for the window.
        weight = _window(f.base, ids)
        matrices.append(z)
        targets.append(np.column_stack((x, y.ravel()[ids], weight)))
        if joint:
            faces = _faces(ids, len(y))
            pick = (x > 0.76) & (f.base.ravel()[faces].max(0) < 0.985)
            star = np.column_stack((ids[pick], faces[:, pick].T))
            index = np.full(y.size, -1, dtype=np.int64)
            index[ids] = np.arange(len(ids)) + offset
            mapped = index[star]
            absent = mapped < 0
            fixed.append(f.base.ravel()[star[absent]])
            indices.append(mapped)
            truth = y.ravel()[star] > 0.9
            labels.append(truth[:, 0] & ~truth[:, 1:].any(1))
        offset += len(ids)
    if not offset:
        return None
    design = np.concatenate(matrices)
    base, target, window = np.concatenate(targets).T
    if joint:
        groups = np.concatenate(indices)
        frozen = np.concatenate(fixed)
        truth = np.concatenate(labels)
        groups[groups < 0] = offset + np.arange(len(frozen))
    center = design.mean(0)
    std = design.std(0).clip(0.001)
    design = np.column_stack([np.ones(offset), ((design - center) / std).clip(-5, 5)])
    # Effective coefficient size is 0.01 xHI per standardized feature.
    # Weight by proximity and potential for isolation without selecting on labels.
    w = 0.1 + window
    w /= w.sum()
    sign = np.where(target > 0.9, 1.0, -1.0)

    def objective(theta: np.ndarray) -> tuple:
        x = base + 0.01 * (design @ theta)
        delta = x - target
        smooth = np.hypot(delta, 0.008)
        margin = -sign * (x - 0.9) / _TEMP
        value = w @ (smooth + _TEMP * np.logaddexp(0, margin))
        grad = w * (delta / smooth - sign * expit(margin))
        if joint and len(groups):
            extra, g = _joint(x, groups, frozen, truth)
            value += extra
            grad += g
        ridge = 0.0002
        return value + 0.5 * ridge * (theta @ theta), 0.01 * (
            design.T @ grad
        ) + ridge * theta

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 150, "gtol": 2e-7, "ftol": 1e-11},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Topology fit did not converge: {result.message}")
    return {
        "mu": center.tolist(),
        "std": std.tolist(),
        "theta": result.x.tolist(),
        "rows": offset,
        "joint_groups": len(groups) if joint else 0,
        "iterations": int(result.nit),
        "dual": dual,
    }


def fit(previous: dict, samples: list) -> dict:
    """Fit all ablations on the training ICs of one frozen parent.

    Parameters
    ----------
    previous : dict
        Trained refinement for this fold.
    samples : list
        Training pairs of source-only states and fine xHI labels.
    """
    parent._check(previous)
    if not samples:
        raise ValueError("Expected training fields")
    return {
        "schema": SCHEMA,
        "previous": previous,
        **{
            name: _fit(samples, dual=name in DUAL, joint=name != "local384")
            for name in ("local384", "star384", "starDual")
        },
    }


def _propose(state: dict, head: dict | None, x: np.ndarray) -> np.ndarray:
    """Blend a bounded residual into the prior without editing binary masks."""
    if head is None:
        return x
    f = state[384]
    ids, z = _features(state, head["dual"])
    z = ((z - head["mu"]) / head["std"]).clip(-5, 5)
    theta = np.asarray(head["theta"])
    proposal = f.base.ravel()[ids] + 0.01 * (theta[0] + z @ theta[1:])
    current = x.ravel()[ids]
    y = x.copy(order="C")
    y.ravel()[ids] = np.clip(
        current + 0.5 * _window(f.base, ids) * np.clip(proposal - current, -0.06, 0.06),
        0,
        f.upper.ravel()[ids],
    )
    return y


def _support(anchor: np.ndarray, raw: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """Attenuate downward corrections where the static 96 view supports neutrality."""
    return raw + expit((coarse - 0.9) / _TEMP) * np.maximum(anchor - raw, 0)


def _decode(head: dict, state: dict, modes: tuple) -> dict:
    if head.get("schema") != SCHEMA:
        raise ValueError("Wrong topology schema")
    f = state[384]
    if any(mode in DUAL for mode in modes) and 96 not in state:
        raise ValueError("Missing 96-direction static view")
    x, audit = parent._decode(head["previous"], state, ("boundary38",))["boundary38"]
    outputs = {"boundary38": (x, audit)}
    reserve = audit["reserve"]
    anchor = network.project(f, f.base, reserve)
    dual = None
    for name in modes:
        if name == "boundary38":
            continue
        if name in DUAL:
            if dual is None:
                dual = _propose(state, head["starDual"], x)
            raw = _support(x, dual, state[96].base) if name == "supportDual" else dual
        else:
            raw = _propose(state, head[name], x)
        outputs[name] = calibration.guarded(f, anchor, network.project(f, raw, reserve))
    return outputs


def predict_all(head: dict, state: dict) -> dict:
    """Score all topology variants on the same two static angular encodings."""
    return _decode(head, state, MODES)


def predict(
    head: dict, source: np.ndarray, capacity: np.ndarray, *, mode: str
) -> tuple:
    """Predict a neutral field with no checkpoint, mask or teacher statistics.

    Parameters
    ----------
    head : dict
        Trained topology model including its frozen parent.
    source, capacity : ndarray
        Photon and hydrogen fields in a periodic L256 box at z=6.5.
    mode : str
        Readout name. Only dual variants require the second static view.

    Returns
    -------
    tuple
        Neutral fraction field and budget diagnostics.
    """
    if (
        source.shape != (128,) * 3
        or capacity.shape != source.shape
        or mode not in MODES
    ):
        raise ValueError("Expected matching L256 inputs and supported topology mode")
    f, rate = original.prepare(source, capacity)
    state = {384: f, "rate": rate}
    if mode in DUAL:
        state[96] = original.ordered.prepare(
            source, capacity, directions=96, min_fraction=original.FRACTION
        )
    return _decode(head, state, (mode,))[mode]
