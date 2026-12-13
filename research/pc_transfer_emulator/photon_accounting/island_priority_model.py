"""Frozen-prefix arrival models for L256, z=6.5, 8L and 32 exposures.

The 20% branch reuses the original donor list. The 3% branch retains
weaker sources too. The control and first five ablations share a fixed inventory.
Additional models test the inventory, singleton agreement and opacity. Paired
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

SCHEMA = "ordered-priority-v5"
CHORD = ("chordNet", "chordVote")
EXIT = ("exitNet", "exitVote", *CHORD)
FINITE = ("finiteNet", "finiteVote", *EXIT)
ADAPTIVE = ("adaptive20", "adaptiveNet", "consensus")
CONTROLS = ("boundary38", "supportDual")
MODES = (
    *CONTROLS,
    "priority20",
    "priority20Net",
    "priority03",
    "priorityNet",
    "priorityGuard",
    *ADAPTIVE,
    *FINITE,
)
_LOCAL = (0, 2, 4, 6, 10, 11, 12, 20, 21, 28, 29, 30, 31, 32, 33)


def prepare(source: np.ndarray, capacity: np.ndarray, *, modes: tuple = MODES) -> dict:
    """Encode each requested donor list once, without labels or checkpoints."""
    if not modes or set(modes).difference(MODES):
        raise ValueError("Unknown priority mode")
    state = {}
    if any(
        m in modes
        for m in (
            "priority20",
            "priority20Net",
            "priorityNet",
            "priorityGuard",
            *ADAPTIVE,
            *FINITE,
        )
    ):
        ledger = {}
        maps, state["priority"] = priority.encode(source, capacity, ledger=ledger)
        state["exit_per_H"] = ledger["exit_per_H"]
        state[384] = original.ordered.from_maps(source, capacity, maps)
        state["rate"] = float(maps[1][12].mean(dtype=float))
        del maps
    else:
        state[384], state["rate"] = original.prepare(source, capacity)
    if "supportDual" in modes:
        state[96] = original.ordered.prepare(
            source, capacity, directions=96, min_fraction=original.FRACTION
        )
    if any(
        m in modes
        for m in (
            "priority03",
            "priorityNet",
            "priorityGuard",
            "adaptiveNet",
            "consensus",
        )
    ):
        state["weak"] = priority.encode(source, capacity, min_fraction=0.03)[1]
    if any(m in modes for m in CHORD):
        state["chord"] = priority.encode(
            source,
            capacity,
            min_fraction=0.03,
            effective_depth=priority.DEPTH,
            chord_weighted=True,
        )[1]
    if any(m in modes for m in FINITE if m not in CHORD):
        state["finite"] = priority.encode(
            source, capacity, min_fraction=0.03, effective_depth=priority.DEPTH
        )[1]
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


def _train(
    samples: list,
    weak: bool,
    steps: int,
    *,
    width: int = 24,
    smooth: float = 0.002,
    factor: float = 1.0,
    seed: int = 71250,
) -> dict | None:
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
        width=width,
        columns=n,
        smooth=smooth,
        factor=factor,
        seed=seed,
    )
    return {**norm, "net": weights}


def fit(previous: dict, samples: list, *, steps: int = 1800) -> dict:
    """Fit controls and bounded residuals on the same training pairs."""
    controls = prior.fit(previous, samples)
    return {
        "schema": SCHEMA,
        "controls": controls,
        "steps": steps,
        "rate_scale": float(np.median([state["rate"] for state, _ in samples])),
        "regular": _train(samples, False, steps),
        "weak": _train(samples, True, steps),
        **{
            key: _train([({**s, "weak": s[key]}, y) for s, y in samples], True, steps)
            for key in ("finite", "chord")
        },
    }


def _correct(head: dict | None, state: dict, weak: bool) -> np.ndarray:
    f = _view(state, weak)
    if head is None:
        return f.base
    out = network.residual(head["net"], _scaled(head, f))
    return f.base + 0.75 * np.clip(out - f.base, -0.02, 0.02)


def _inventory(head: dict, state: dict) -> tuple:
    """Combine two source-only estimates using the training fold's median rate."""
    f = state[384]
    scale = float(head["rate_scale"])
    rate = float(state["rate"])
    if not np.isfinite([scale, rate]).all() or min(scale, rate) < 0:
        raise ValueError("Invalid escape rate or calibration")
    baseline, used = original._rate_budget(
        head["controls"]["previous"]["previous"], f, rate
    )
    # The implied reserve includes excess stranded on a frozen graph.
    # It is a feature. Only the final projected inventory closes the ledger.
    _bounded(state, "priority")
    proxy = float(f.energy - 1 + np.mean(f.density * state["priority"]))
    weight = 0.1 + 0.9 * rate / (rate + scale) if rate > 0 else 0.0
    amount = baseline + weight * (proxy - baseline)
    budget = float(
        np.clip(
            amount,
            max(0.0, f.energy - 1),
            max(0.0, f.energy - 1 + np.mean(f.density * f.upper)),
        )
    )
    return budget, {
        "rate_reserve": baseline,
        "used_rate_fit": used,
        "priority_proxy": proxy,
        "proxy_weight": weight,
    }


def _consensus(f: network.Field, x: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Shrink isolated positive disagreements smoothly before mass projection."""
    from scipy.special import expit

    center = x.ravel()[f.ids]
    high = x.ravel()[_faces(f.ids, len(x))].max(0)
    window = np.exp(-0.5 * ((center - 0.9) / 0.025) ** 2) * expit((0.9 - high) / 0.01)
    out = x.copy(order="C")
    out.ravel()[f.ids] += window * np.clip(other.ravel()[f.ids] - center, -0.02, 0)
    return out


def _project(f: network.Field, x: np.ndarray, inventory: float) -> tuple:
    pred, audit = network.project(f, x, inventory)
    defect = float(np.mean(f.density * x) + f.energy - 1 - inventory)
    return pred, {**audit, "priority_mass_defect_before_projection": defect}


def _finite(head: dict, state: dict, modes: tuple) -> dict:
    """Exit modes require no evaluation of the old neural controls."""
    f = state[384]
    out = {}
    for key, group in (
        ("finite", ("finiteNet", "finiteVote", "exitNet", "exitVote")),
        ("chord", CHORD),
    ):
        requested = [m for m in group if m in modes]
        if not requested:
            continue
        raw = _correct(head[key], {**state, "weak": state[key]}, True)
        for mode in requested:
            candidate = (
                _consensus(f, raw, _bounded(state, "priority"))
                if mode.endswith("Vote")
                else raw
            )
            if mode in EXIT:
                inventory = state.get("exit_per_H")
                if (
                    inventory is None
                    or not np.isfinite(inventory)
                    or not 0 <= inventory <= f.energy + 1e-12
                ):
                    raise ValueError("Invalid or missing prefix exit flux")
                metadata = {"exit_per_H": float(inventory)}
            else:
                inventory, metadata = _inventory(head, state)
            field, record = _project(f, candidate, inventory)
            out[mode] = (
                field,
                {
                    **record,
                    **metadata,
                    "effective_depth": priority.DEPTH,
                    "chord_weighted": key == "chord",
                },
            )
    return out


def _decode(head: dict, state: dict, modes: tuple) -> dict:
    if head.get("schema") != SCHEMA:
        raise ValueError("Wrong priority schema")
    if all(k in FINITE for k in modes):
        return _finite(head, state, modes)
    names = CONTROLS if "supportDual" in modes else CONTROLS[:1]
    outputs = prior._decode(head["controls"], state, names)
    budget = outputs["boundary38"][1]["reserve"]
    f = state[384]

    def project(x: np.ndarray, inventory: float = budget) -> tuple:
        return _project(f, x, inventory)

    if "priority20" in modes:
        outputs["priority20"] = project(_bounded(state, "priority"))
    if "priority20Net" in modes or "adaptive20" in modes:
        regular = _correct(head["regular"], state, False)
        if "priority20Net" in modes:
            outputs["priority20Net"] = project(regular)
    if "priority03" in modes:
        outputs["priority03"] = project(_bounded(state, "weak"))
    if any(
        k in modes for k in ("priorityNet", "priorityGuard", "adaptiveNet", "consensus")
    ):
        weak = _correct(head["weak"], state, True)
    if "priorityNet" in modes or "priorityGuard" in modes:
        candidate = project(weak)
        outputs["priorityNet"] = candidate
        if "priorityGuard" in modes:
            anchor = network.project(f, f.base, budget)
            outputs["priorityGuard"] = calibration.guarded(f, anchor, candidate)
    outputs.update(_finite(head, state, modes))
    if any(k in modes for k in ADAPTIVE):
        available, info = _inventory(head, state)
        for mode in ADAPTIVE:
            if mode not in modes:
                continue
            if mode == "adaptive20":
                x = regular
            elif mode == "adaptiveNet":
                x = weak
            else:
                x = _consensus(f, weak, _bounded(state, "priority"))
            field, record = project(x, available)
            outputs[mode] = field, {**record, **info}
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
