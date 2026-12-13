"""Frozen-prefix arrival models for L256, z=6.5, 8L and 32 exposures.

The 20% branch reuses the original donor list. The 3% branch retains
weaker sources too. All outputs have the same fitted inventory. Paired
residual networks see only the training ICs and never a teacher at inference.
"""

from dataclasses import replace

import numpy as np

from . import island_cached_model as calibration
from . import island_ordered_model as original
from . import island_priority as priority
from . import island_static_model as network
from . import island_topology_model as prior
from .island_refine_context import _faces, _scaled

SCHEMA = "ordered-priority-v1"
CONTROLS = ("boundary38", "supportDual")
MODES = (
    *CONTROLS,
    "priority20",
    "priority20Net",
    "priority03",
    "priorityNet",
    "priorityGuard",
)
_LOCAL = (0, 2, 4, 6, 10, 11, 12, 20, 21, 28, 29, 30, 31, 32, 33)


def prepare(source: np.ndarray, capacity: np.ndarray, *, modes: tuple = MODES) -> dict:
    """Encode each requested donor list once, without labels or checkpoints."""
    if not modes or set(modes).difference(MODES):
        raise ValueError("Unknown priority mode")
    state = {}
    if any(
        m in modes
        for m in ("priority20", "priority20Net", "priorityNet", "priorityGuard")
    ):
        maps, state["priority"] = priority.encode(source, capacity)
        state[384] = original.ordered.from_maps(source, capacity, maps)
        state["rate"] = float(maps[1][12].mean(dtype=float))
        del maps
    else:
        state[384], state["rate"] = original.prepare(source, capacity)
    if "supportDual" in modes:
        state[96] = original.ordered.prepare(
            source, capacity, directions=96, min_fraction=original.FRACTION
        )
    if any(m in modes for m in ("priority03", "priorityNet", "priorityGuard")):
        state["weak"] = priority.encode(source, capacity, min_fraction=0.03)[1]
    return state


def _bounded(state: dict, key: str) -> np.ndarray:
    f = state[384]
    x = state.get(key)
    if (
        x is None
        or x.shape != f.base.shape
        or not np.isfinite(x).all()
        or np.any((x < 0) | (x > 1))
    ):
        raise ValueError(f"Invalid {key} proposal")
    return np.minimum(x, f.upper)


def _view(state: dict, weak: bool) -> network.Field:
    f = state[384]
    p = _bounded(state, "priority")
    raw = _bounded(state, "weak") if weak else p
    ids = f.ids
    x = raw.ravel()[ids]
    delta = x - f.base.ravel()[ids]
    near = raw.ravel()[_faces(ids, len(raw))]
    cols = [
        f.features[:, _LOCAL],
        x,
        delta,
        np.arcsinh(delta / 0.02),
        np.sqrt(x),
        np.sqrt(np.maximum(0, 1 - x)),
        near.mean(0),
        near.std(0),
        near.max(0),
        np.sort(near, axis=0)[-2],
    ]
    if weak:
        gap = x - p.ravel()[ids]
        cols.extend([gap, np.arcsinh(gap / 0.002)])
    return replace(f, base=raw, features=np.column_stack(cols))


def _train(samples: list, weak: bool, steps: int) -> dict | None:
    rows = [(_view(s, weak), target) for s, target in samples]
    features = np.vstack([f.features for f, _ in rows])
    if not len(features):
        return None
    norm = {
        "mu": features.mean(0).tolist(),
        "scale": features.std(0).clip(0.001).tolist(),
    }
    n = features.shape[1]
    del features
    weights = network.neural.fit(
        [_scaled(norm, f).training_row(y) for f, y in rows],
        steps=steps,
        width=24,
        columns=n,
        smooth=0.002,
        factor=1.0,
    )
    return {**norm, "net": weights}


def fit(previous: dict, samples: list, *, steps: int = 1800) -> dict:
    """Fit controls and two bounded residuals on the same training pairs."""
    controls = prior.fit(previous, samples)
    return {
        "schema": SCHEMA,
        "controls": controls,
        "steps": steps,
        "regular": _train(samples, False, steps),
        "weak": _train(samples, True, steps),
    }


def _correct(head: dict | None, state: dict, weak: bool) -> np.ndarray:
    f = _view(state, weak)
    if head is None:
        return f.base
    out = network.residual(head["net"], _scaled(head, f))
    return f.base + 0.75 * np.clip(out - f.base, -0.02, 0.02)


def _decode(head: dict, state: dict, modes: tuple) -> dict:
    if head.get("schema") != SCHEMA:
        raise ValueError("Wrong priority schema")
    names = CONTROLS if "supportDual" in modes else CONTROLS[:1]
    outputs = prior._decode(head["controls"], state, names)
    budget = outputs["boundary38"][1]["reserve"]
    f = state[384]

    def project(x: np.ndarray) -> tuple:
        pred, audit = network.project(f, x, budget)
        defect = float(np.mean(f.density * x) + f.energy - 1 - budget)
        return pred, {**audit, "priority_mass_defect_before_projection": defect}

    if "priority20" in modes:
        outputs["priority20"] = project(_bounded(state, "priority"))
    if "priority20Net" in modes:
        outputs["priority20Net"] = project(_correct(head["regular"], state, False))
    if "priority03" in modes:
        outputs["priority03"] = project(_bounded(state, "weak"))
    if "priorityNet" in modes or "priorityGuard" in modes:
        candidate = project(_correct(head["weak"], state, True))
        outputs["priorityNet"] = candidate
        if "priorityGuard" in modes:
            anchor = network.project(f, f.base, budget)
            outputs["priorityGuard"] = calibration.guarded(f, anchor, candidate)
    return {name: outputs[name] for name in modes}


def predict_all(head: dict, state: dict) -> dict:
    """Forecast all controls and ablations on one cached source state."""
    return _decode(head, state, MODES)


def predict(
    head: dict, source: np.ndarray, capacity: np.ndarray, *, mode: str
) -> tuple:
    """Forecast xHI and return the corresponding photon ledger for one L256 case.

    Parameters
    ----------
    head : dict
        Fitted model for the selected training fold.
    source, capacity : ndarray
        Input photons and hydrogen atoms on the periodic grid.
    mode : str
        One of MODES, explicitly chosen by the caller.
    """
    if (
        source.shape != (128,) * 3
        or capacity.shape != source.shape
        or mode not in MODES
    ):
        raise ValueError("Expected L256 fields and a supported mode")
    if head.get("schema") != SCHEMA:
        raise ValueError("Wrong priority schema")
    return _decode(head, prepare(source, capacity, modes=(mode,)), (mode,))[mode]
