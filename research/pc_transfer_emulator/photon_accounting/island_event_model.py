"""Train a bounded neural correction on compressed activation features.

The 3% and all-emitter views have separate learned weights. Each carries
its own unabsorbed inventory into the common conservative projection.
The static chord and uncorrected activation modes expose the value of the
graph and the neural correction independently.
"""

import numpy as np

from . import island_event as event
from . import island_priority_model as parent

SCHEMA = "activation-residual-v1"
CUTS = {"event03": 0.03, "eventAll": 0.0}
SUFFIXES = ("", "Net", "Blend", "Vote", "Old")
MODES = (*parent.CHORD, *(k + m for k in CUTS for m in SUFFIXES))


def prepare(source: np.ndarray, capacity: np.ndarray, *, modes: tuple = MODES) -> dict:
    """Compute only the source views required by the requested forecasts."""
    if not modes or set(modes).difference(MODES):
        raise ValueError("Unknown activation mode")
    ctrl = ("chordNet",) if set(modes).intersection(parent.CHORD) else ("priority20",)
    state = parent.prepare(source, capacity, modes=ctrl)
    for key, cut in CUTS.items():
        if any(mode.startswith(key) for mode in modes):
            state[key], state[key + "_ledger"] = event.encode(
                source, capacity, min_fraction=cut
            )
    return state


def fit(samples: list, *, steps: int = 1800) -> dict:
    """Fit all heads on the same ICs, with labels only at training time."""
    if not samples or type(steps) is not int or steps < 1:
        raise ValueError("Need training cases and positive update count")
    return {
        "schema": SCHEMA,
        "steps": steps,
        **{
            key: parent._train(
                [({**s, "weak": s[key]}, y) for s, y in samples], True, steps
            )
            for key in ("chord", *CUTS)
        },
    }


def _decode(head: dict, state: dict, modes: tuple) -> dict:
    if head.get("schema") != SCHEMA or not modes or set(modes).difference(MODES):
        raise ValueError("Invalid activation model or mode")
    out = parent._finite(head, state, tuple(k for k in modes if k in parent.CHORD))
    f = state[384]
    for key, cut in CUTS.items():
        selected = [mode for mode in modes if mode.startswith(key)]
        if not selected:
            continue
        proposal = parent._bounded(state, key)
        ledger = state[key + "_ledger"]
        if selected != [key]:
            corrected = parent._correct(head[key], {**state, "weak": state[key]}, True)
        for mode in selected:
            suffix = mode[len(key) :]
            if not suffix:
                raw = proposal
            elif suffix == "Blend":
                raw = 0.5 * (proposal + corrected)
            elif suffix == "Vote":
                raw = parent._consensus(
                    f, corrected, parent._bounded(state, "priority")
                )
            else:
                raw = corrected
            old = suffix == "Old"
            budget = state["exit_per_H"] if old else ledger["exit_per_H"]
            if not np.isfinite(budget) or not 0 <= budget <= f.energy + 1e-12:
                raise ValueError("Invalid exit flux")
            x, audit = parent._project(f, raw, budget)
            out[mode] = (
                x,
                {
                    **audit,
                    "activation": ledger,
                    "min_fraction": cut,
                    "inventory_source": "priority20" if old else key,
                },
            )
    return out


def predict_all(head: dict, state: dict) -> dict:
    """Score all ablations on one cached input."""
    return _decode(head, state, MODES)


def predict(
    head: dict, source: np.ndarray, capacity: np.ndarray, *, mode: str
) -> tuple:
    """Predict xHI and return the ledger for a 2 cMpc grid at z=6.5.

    Parameters
    ----------
    head : dict
        A fitted activation model.
    source, capacity : ndarray
        Periodic photon and hydrogen fields for the full exposure.
    mode : str
        One explicit member of MODES. Only its required inputs are encoded.
    """
    if head.get("schema") != SCHEMA or mode not in MODES:
        raise ValueError("Invalid activation model or mode")
    state = prepare(source, capacity, modes=(mode,))
    return _decode(head, state, (mode,))[mode]
