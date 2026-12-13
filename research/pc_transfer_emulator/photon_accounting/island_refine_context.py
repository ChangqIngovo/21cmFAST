"""Correct transitions near xHI = 0.9 using local exposure and six periodic faces."""

from dataclasses import replace

import numpy as np
from scipy.special import expit

from . import island_exposure_numpy as neural
from . import island_static_model as network

SCHEMA = "ordered-boundary-v1"
_LOCAL = (0, 2, 4, 6, 10, 11, 12, 28, 29, 30, 31, 32, 33)
_EXPOSURE = (6, 28, 29, 30, 31, 32, 33)
_COLUMNS = len(_LOCAL) + 4 + 3 * len(_EXPOSURE)


def _faces(ids: np.ndarray, n: int) -> np.ndarray:
    """Gather flat indices of the six neighbors only for selected grids."""
    neighbors = []
    for stride in (n * n, n, 1):
        pos = ids // stride % n
        neighbors.extend(ids + ((pos + sign) % n - pos) * stride for sign in (-1, 1))
    return np.array(neighbors)


def _region(f: network.Field) -> network.Field:
    if f.features.shape != (len(f.ids), 34):
        raise ValueError("Expected extended 384-direction ordered features")
    keep = (f.base.ravel()[f.ids] > 0.52) & (f.upper.ravel()[f.ids] > 0.84)
    ids = f.ids[keep]
    local = f.features[keep][:, _LOCAL]
    faces = _faces(ids, len(f.base))
    x = f.base.ravel()[faces]
    cols = [local, x.mean(0), x.std(0), x.max(0), np.sort(x, axis=0)[-2]]
    # Unrepresented neighbors contribute zero to exposure statistics.
    # Reuse one buffer, including active neighbors outside the training window.
    full = np.zeros(f.base.size)
    for j in _EXPOSURE:
        full[f.ids] = f.features[:, j]
        volume = full[faces]
        cols.extend([volume.mean(0), volume.std(0), volume.max(0)])
    return replace(f, ids=ids, features=np.column_stack(cols))


def _scaled(head: dict, f: network.Field) -> network.Field:
    x = ((f.features - head["mu"]) / head["scale"]).clip(-5, 5)
    return replace(f, features=x)


def fit(samples: list, *, steps: int = 2000) -> dict:
    """Learn corrections in an input-selected near-neutral region.

    Parameters
    ----------
    samples : list
        Pairs of extended ordered fields and xHI labels from training ICs.
    steps : int
        AdamW updates for the two 24-unit hidden layers.

    Returns
    -------
    dict
        Serializable training-fold scaling and weights. The model is an
        identity correction when no grids qualify.
    """
    pairs = [(_region(f), y) for f, y in samples]
    if not any(len(f.ids) for f, _ in pairs):
        return {"schema": SCHEMA, "net": None}
    all_features = np.vstack([f.features for f, _ in pairs])
    head = {
        "schema": SCHEMA,
        "mu": all_features.mean(0).tolist(),
        "scale": all_features.std(0).clip(0.001).tolist(),
    }
    del all_features
    rows = [_scaled(head, f).training_row(y) for f, y in pairs]
    head["net"] = neural.fit(
        rows, columns=_COLUMNS, width=24, steps=steps, smooth=0.006, factor=5
    )
    return head


def correct(head: dict, field: network.Field, x: np.ndarray) -> np.ndarray:
    """Taper the local correction where all anchor neighbors are ionized.

    Parameters
    ----------
    head : dict
        Fitted context model from the matching fold.
    field : network.Field
        Extended ordered descriptors with 384 directions.
    x : ndarray
        Input-only neutral fraction before this correction.

    Returns
    -------
    ndarray
        Bounded proposal. The caller must project to the chosen mass.
    """
    if head.get("schema") != SCHEMA:
        raise ValueError("Unexpected boundary model schema")
    if x.shape != field.base.shape or not np.isfinite(x).all():
        raise ValueError("Invalid xHI anchor")
    result = np.clip(np.asarray(x, dtype=float), 0, field.upper).copy(order="C")
    if head["net"] is None:
        return result
    f = _region(field)
    if not len(f.ids):
        return result
    estimate = network.residual(head["net"], _scaled(head, f)).ravel()[f.ids]
    current = result.ravel()[f.ids]
    top = result.ravel()[_faces(f.ids, len(result))].max(0)
    weight = (
        0.5 * np.exp(-0.5 * ((current - 0.9) / 0.075) ** 2) * expit((top - 0.9) / 0.015)
    )
    result.ravel()[f.ids] = current + weight * np.clip(estimate - current, -0.08, 0.08)
    return result
