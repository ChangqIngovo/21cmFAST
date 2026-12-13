"""Single-activation models with an exposure-start snapshot of neutral columns.

Training uses sparse final fields. Forecasts require only native source
and capacity cubes. All models use one compressed graph per prediction,
plus the static priority context. Graph-only variants have no fitted
residual. The frozen and refitted variants use the same half correction.
"""

import numpy as np

from . import island_event as event
from . import island_event_model as full
from . import island_priority_model as parent

SCHEMA = "activation-carry-taper-v1"
GRAPHS = {
    "eventAll": {},
    "mix030": {"weak_limit": 0.03},
    "startAll": {"freeze_incoming": True},
    "start030": {"weak_limit": 0.03, "freeze_incoming": True},
    "carryAll": {"carry": True},
    "carry030": {"weak_limit": 0.03, "carry": True},
}
TRAINED = ("carryAll", "carry030")
# Hold graph, inventory and residual amplitude fixed when switching heads.
CHOICES = {k: (k, "raw") for k in GRAPHS}
CHOICES.update(
    {
        "eventAllBlend": ("eventAll", "frozen"),
        "mix030Transfer": ("mix030", "frozen"),
        **{k + "Transfer": (k, "frozen") for k in (*TRAINED, "startAll", "start030")},
        **{k + s: (k, s) for k in TRAINED for s in ("Small", "Expanded")},
    }
)
MODES = tuple(CHOICES)


def prepare(source: np.ndarray, capacity: np.ndarray, *, modes: tuple = MODES) -> dict:
    """Encode just the graphs required by the selected readouts."""
    if not modes or set(modes).difference(MODES):
        raise ValueError("Unknown carry mode")
    state = parent.prepare(source, capacity, modes=("priority20",))
    for k in dict.fromkeys(CHOICES[m][0] for m in modes):
        state[k], state[k + "_ledger"] = event.encode(
            source, capacity, min_fraction=0.0, **GRAPHS[k]
        )
    return state


def fit(previous: dict, core: list, extra: list, *, steps: int = 1800) -> dict:
    """Fit nested samples without changing the controls or loss.

    Parameters
    ----------
    previous : dict
        Frozen activation weights for the original four training ICs.
    core, extra : list
        Pairs of input-only states and training xHI, with disjoint ICs.
    steps : int
        Number of updates for each fit.
    """
    if (
        previous.get("schema") != full.SCHEMA
        or not core
        or not extra
        or type(steps) is not int
        or steps < 1
    ):
        raise ValueError(
            "Expected activation weights, two training blocks and positive updates"
        )
    heads = {"frozen": previous["eventAll"]}
    for k in TRAINED:
        for suffix, samples in (("Small", core), ("Expanded", core + extra)):
            heads[k + suffix] = parent._train(
                [({**s, "weak": s[k]}, y) for s, y in samples], True, steps
            )
    return {"schema": SCHEMA, "steps": steps, "heads": heads}


def _decode(head: dict, state: dict, modes: tuple) -> dict:
    if head.get("schema") != SCHEMA or not modes or set(modes).difference(MODES):
        raise ValueError("Invalid carry model or mode")
    f = state[384]
    out = {}
    for mode in modes:
        k, style = CHOICES[mode]
        ledger = state[k + "_ledger"]
        expected = GRAPHS[k]
        carry = expected.get("carry", False)
        freeze = carry or expected.get("freeze_incoming", False)
        if (
            bool(ledger.get("carry")) != carry
            or (carry and not ledger.get("continuous"))
            or bool(ledger.get("freeze_incoming")) != freeze
            or ledger.get("leakage", "asymptotic") != "asymptotic"
            or ledger.get("resolve_all", False)
        ):
            raise ValueError("Unexpected activation closure")
        budget = ledger["exit_per_H"]
        if not np.isfinite(budget) or not 0 <= budget <= f.energy + 1e-12:
            raise ValueError("Invalid carry exit inventory")
        base = parent._bounded(state, k)
        if style == "raw":
            proposal = base
        else:
            ident = "frozen" if style == "frozen" else mode
            net = head["heads"][ident]
            corrected = parent._correct(net, {**state, "weak": state[k]}, True)
            proposal = 0.5 * (base + corrected)
        x, audit = parent._project(f, proposal, budget)
        out[mode] = (
            x,
            {
                **audit,
                "activation": ledger,
                "inventory_source": k,
                "residual_source": style,
            },
        )
    return out


def predict_all(head: dict, state: dict) -> dict:
    """Decode all paired ablations from a shared input-only state."""
    return _decode(head, state, MODES)


def predict(
    head: dict, source: np.ndarray, capacity: np.ndarray, *, mode: str
) -> tuple:
    """Run one requested mode at 2 cMpc spacing, z=6.5 and path length 8L.

    Parameters
    ----------
    head : dict
        Carry model with the requested weights. Raw modes need only the schema.
    source, capacity : ndarray
        Co-registered photon and hydrogen grids.
    mode : str
        Name from MODES, for example carry030Expanded.
    """
    if head.get("schema") != SCHEMA or mode not in CHOICES:
        raise ValueError("Unexpected carry model or mode")
    state = prepare(source, capacity, modes=(mode,))
    return _decode(head, state, (mode,))[mode]
