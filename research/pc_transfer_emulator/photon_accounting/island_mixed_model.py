"""Adaptive angular resolution for weak sources in the activation emulator.

All positive emitters use the same graph. The 96-direction subset is
assigned by total photons per local H, with a separate quadrature for the
brighter emitters. Each grid can receive links from either family. We fit
separate neural residuals and retain the same independent exit inventory
for every correction to a given graph.
"""

import numpy as np

from . import island_event as event
from . import island_event_model as full
from . import island_priority_model as parent

SCHEMA = "mixed-activation-v1"
LIMITS = {"mix010": 0.01, "mix030": 0.03, "mix100": 0.10}
SUFFIXES = ("", "Net", "Blend", "Transfer")
CONTROLS = ("event03Blend", "eventAll", "eventAllNet", "eventAllBlend")
MODES = (*CONTROLS, *(k + m for k in LIMITS for m in SUFFIXES))


def prepare(source: np.ndarray, capacity: np.ndarray, *, modes: tuple = MODES) -> dict:
    """Build shared source-only activation features for the requested modes."""
    if not modes or set(modes).difference(MODES):
        raise ValueError("Unknown mixed mode")
    baseline = tuple(m for m in modes if m in CONTROLS)
    if baseline:
        state = full.prepare(source, capacity, modes=baseline)
    else:
        state = parent.prepare(source, capacity, modes=("priority20",))
    for key, limit in LIMITS.items():
        if any(m.startswith(key) for m in modes):
            state[key], state[key + "_ledger"] = event.encode(
                source, capacity, min_fraction=0.0, weak_limit=limit
            )
    return state


def fit(previous: dict, samples: list, *, steps: int = 1800) -> dict:
    """Fit a width-24 SiLU residual per mixed graph using training labels only.

    Parameters
    ----------
    previous : dict
        Frozen all-emitter and 3% controls for the same training split.
    samples : list
        Pairs of input features and the final training target.
    steps : int
        AdamW updates for each new residual.
    """
    if (
        previous.get("schema") != full.SCHEMA
        or not samples
        or type(steps) is not int
        or steps < 1
    ):
        raise ValueError("Expected a frozen activation model and training cases")
    return {
        "schema": SCHEMA,
        "limits": LIMITS.copy(),
        "steps": steps,
        "controls": previous,
        "heads": {
            k: parent._train(
                [({**s, "weak": s[k]}, y) for s, y in samples], True, steps
            )
            for k in LIMITS
        },
    }


def _decode(head: dict, state: dict, modes: tuple) -> dict:
    if (
        head.get("schema") != SCHEMA
        or head.get("limits") != LIMITS
        or not modes
        or set(modes).difference(MODES)
    ):
        raise ValueError("Invalid mixed activation model or mode")
    baseline = tuple(m for m in modes if m in CONTROLS)
    previous = head["controls"]
    out = full._decode(previous, state, baseline) if baseline else {}
    f = state[384]
    for k, limit in LIMITS.items():
        selected = [m for m in modes if m.startswith(k)]
        if not selected:
            continue
        ledger = state[k + "_ledger"]
        budget = ledger["exit_per_H"]
        if not np.isfinite(budget) or not 0 <= budget <= f.energy + 1e-12:
            raise ValueError("Invalid mixed exit flux")
        base = parent._bounded(state, k)
        view = {**state, "weak": state[k]}
        proposals = {"": base}
        if any(m in selected for m in (k + "Net", k + "Blend")):
            proposals["Net"] = parent._correct(head["heads"][k], view, True)
            proposals["Blend"] = 0.5 * (base + proposals["Net"])
        if k + "Transfer" in selected:
            # Freeze the all-emitter neural readout to isolate the effect of
            # retraining. Use the same 50% weight as the Blend control.
            correction = parent._correct(previous["eventAll"], view, True)
            proposals["Transfer"] = 0.5 * (base + correction)
        for mode in selected:
            x, audit = parent._project(f, proposals[mode[len(k) :]], budget)
            out[mode] = (
                x,
                {
                    **audit,
                    "activation": ledger,
                    "weak_limit": limit,
                    "inventory_source": k,
                },
            )
    return out


def predict_all(head: dict, state: dict) -> dict:
    """Compare all angular and residual controls on the same inputs."""
    return _decode(head, state, MODES)


def predict(
    head: dict, source: np.ndarray, capacity: np.ndarray, *, mode: str
) -> tuple:
    """Predict one 8L neutral field at z=6.5 with 2 cMpc grids.

    Parameters
    ----------
    head : dict
        Mixed model trained with fit.
    source, capacity : ndarray
        Native photon and hydrogen amounts for a periodic cube.
    mode : str
        One requested mode. Each mixed mode evaluates one adaptive graph.
    """
    if (
        head.get("schema") != SCHEMA
        or head.get("limits") != LIMITS
        or mode not in MODES
    ):
        raise ValueError("Invalid mixed activation model or mode")
    return _decode(head, prepare(source, capacity, modes=(mode,)), (mode,))[mode]


def transfer(
    previous: dict,
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    mode: str = "mix030Transfer",
) -> tuple:
    """Run an adaptive graph directly from frozen activation weights.

    Parameters
    ----------
    previous : dict
        The unmodified activation_32_z65.json readout.
    source, capacity : ndarray
        Co-registered photons and hydrogen. No field labels are needed.
    mode : str
        A mixed graph with the raw proposal or 50% transferred residual.
    """
    if previous.get("schema") != full.SCHEMA or mode not in {
        name + suffix for name in LIMITS for suffix in ("", "Transfer")
    }:
        raise ValueError(
            "Expected original activation weights and a transfer or raw mode"
        )
    head = {"schema": SCHEMA, "limits": LIMITS, "controls": previous}
    return predict(head, source, capacity, mode=mode)
