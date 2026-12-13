"""Refine the archived 384-direction readout without changing its encoder.

Replay the parent, change only the reserve, then separately test a local
context correction and a bounded combination of the two spatial heads.
The spectral limit is relative to a source-only, same-mass anchor. The
teacher power, mean and mask are reserved for evaluation.
"""

import numpy as np

from . import island_cached_model as calibration
from . import island_ordered_model as parent
from . import island_refine_context as context
from . import island_static_model as network

SCHEMA = "ordered-refinement-v1"
MODES = ("guarded43", "mixed43", "boundary38", "limited43", "robust38")
_EXTRA = (
    "depth",
    "width",
    "strongest_share",
    "late_share",
    "early_gain",
    "incoming_rate",
)


def fit(previous: dict, samples: list, *, steps: int = 2000) -> dict:
    """Keep the prior angular weights and train only on this fold's training ICs.

    Parameters
    ----------
    previous : dict
        Ordered model for the same held-out IC.
    samples : list
        Training pairs of ordered source states and 384-direction targets.
    steps : int
        Number of updates to the context network.

    Returns
    -------
    dict
        Self-contained model with no reference arrays or teacher statistics.
    """
    parent._check(previous)
    if not samples or steps < 1:
        raise ValueError("Need training pairs and a positive number of updates")
    pairs = [(s[384], y) for s, y in samples]
    return {
        "schema": SCHEMA,
        "previous": previous,
        "steps": steps,
        "context": context.fit(pairs, steps=steps),
    }


def _limited(base: np.ndarray, small: np.ndarray, full: np.ndarray) -> np.ndarray:
    """Bound disagreement to one spatial residual scale before mixing the heads."""
    scale = 0.006 + 0.044 * np.sqrt(np.maximum(0, 4 * base * (1 - base)))
    return small + 0.75 * np.clip(full - small, -scale, scale)


def _diagnose(
    previous: dict, field: network.Field, small: np.ndarray, full: np.ndarray
) -> dict:
    """Audit the six extra inputs against training normalization, without labels."""
    head = previous["singleton43"]
    center, std = (np.asarray(head[key])[-6:] for key in ("center", "std"))
    if not len(field.ids):
        return {"active": 0}
    z = np.abs((field.features[:, -6:] - center) / std)
    diff = np.abs((full - small).ravel()[field.ids])
    outside = (z > 5).any(axis=1)
    return {
        "active": len(field.ids),
        "outside_5sigma": int(outside.sum()),
        "abs_head_gap_over_0p1": int((diff > 0.1).sum()),
        "outside_and_gap_over_0p1": int(((diff > 0.1) & outside).sum()),
        "extended_inputs": {
            name: {
                "max_abs_z": float(z[:, i].max()),
                "outside_5sigma": int((z[:, i] > 5).sum()),
            }
            for i, name in enumerate(_EXTRA)
        },
    }


def _check(head: dict) -> None:
    if head.get("schema") != SCHEMA:
        raise ValueError("Wrong refinement schema")
    parent._check(head["previous"])


def _decode(head: dict, state: dict, modes: tuple) -> dict:
    """Apply only requested readouts on one 384-direction state."""
    _check(head)
    f = state[384]
    previous = head["previous"]
    limited = "limited43" in modes or "robust38" in modes
    names = ("guarded43", "spatial37", "singleton43") if limited else ("guarded43",)
    prior = parent._decode(previous, f, state["rate"], names)
    guarded, audit = prior["guarded43"]
    result = {"guarded43": prior["guarded43"]}
    if modes == ("guarded43",):
        return result

    # Average the two physical reserves, before changing the map. The rate
    # estimate falls back to the same positive calibration as guarded43.
    alt, used = parent._rate_budget(previous, f, state["rate"])
    floor = max(f.energy - 1.0, 0.0)
    alt = float(np.clip(alt, floor, f.energy - 1.0 + np.mean(f.density * f.upper)))
    budget = 0.5 * (audit["reserve"] + alt)
    info = {
        "calibrated_reserve": audit["reserve"],
        "rate_reserve": alt,
        "used_rate_fit": used,
    }
    x, receipt = network.project(f, guarded, budget)
    result["mixed43"] = x, {**receipt, **info}
    if modes == ("mixed43",):
        return result

    anchor = network.project(f, f.base, budget)

    def finish(name: str, proposal: np.ndarray) -> None:
        pred, report = calibration.guarded(
            f, anchor, network.project(f, proposal, budget)
        )
        result[name] = pred, {**report, **info}

    if "boundary38" in modes:
        finish("boundary38", context.correct(head["context"], f, x))
    if limited:
        small, full = prior["spatial37"][0], prior["singleton43"][0]
        if len(modes) > 1:
            info["head_comparison"] = _diagnose(previous, f, small, full)
        q = _limited(f.base, small, full)
        finish("limited43", q)
        if "robust38" in modes:
            finish(
                "robust38", context.correct(head["context"], f, result["limited43"][0])
            )
    return result


def predict_all(head: dict, state: dict) -> dict:
    """Compare the frozen model and four ablations using one source encoding."""
    return _decode(head, state, MODES)


def predict(
    head: dict, source: np.ndarray, capacity: np.ndarray, *, mode: str
) -> tuple:
    """Forecast an 8L neutral field at z=6.5 without training data or cache files.

    Parameters
    ----------
    head : dict
        Frozen refinement weights including the original ordered model.
    source, capacity : ndarray
        Co-registered photons and hydrogen atoms in a 256 cMpc periodic box.
    mode : str
        Explicitly select one member of MODES.

    Returns
    -------
    tuple
        Neutral fraction and its inventory and projection diagnostics.
    """
    _check(head)
    if (
        source.shape != (128,) * 3
        or capacity.shape != source.shape
        or mode not in MODES
    ):
        raise ValueError("Expected matching L256 inputs and a supported mode")
    field, rate = parent.prepare(source, capacity)
    return _decode(head, {384: field, "rate": rate}, (mode,))[mode]
