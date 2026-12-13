"""Paired angular controls and supervised 8L readouts for ordered onsets.

The learned models consume only the 384-direction static features. The
96-direction calculation is a separate ablation and is skipped in inference.
"""

from dataclasses import replace

import numpy as np

from . import island_cached_model as calibration
from . import island_exposure_numpy as neural
from . import island_ordered as ordered
from . import island_star_loss
from . import island_static_model as network

SCHEMA = "ordered-8L-readouts-v1"
FRACTION = 0.2
HEADS = ("spatial37", "extended43", "singleton43")
RATES = ("rate37", "rate43", "rate_blend")
MODES = ("raw96", "raw384", "reserve384", *HEADS, "guarded43", *RATES)


def _fit_rate(points: list) -> dict | None:
    """Fit the reciprocal escape delay on the training fields alone.

    The empirical correction is dR = J / (a + b J), where J is the slope
    of the unallocated yield with respect to the terminal exposure. Allow
    saturation, constrain the delay to at most one dose, and fall back to
    the positive inventory model when the sign assumption is unsupported.
    """
    data = np.asarray(points, dtype=float)
    if not np.isfinite(data).all() or np.any(data[:, 0] < 0):
        raise ValueError("Invalid escape rates")
    j, delta = data.T
    if np.any((j <= 0) | (delta <= 0)):
        return None
    reciprocal = j / delta
    design = np.column_stack((np.ones_like(j), j))
    coef, _, rank, _ = np.linalg.lstsq(design, reciprocal, rcond=None)
    a, b = coef
    if rank < 2 or b < 0:
        a, b = reciprocal.mean(), 0.0
    if a < 32.0:
        a = 32.0
        b = max(0.0, float(np.dot(j, reciprocal - a) / np.dot(j, j)))
    return {"a": float(a), "b": float(b)}


def _rate_budget(head: dict, field: network.Field, rate: float) -> tuple[float, bool]:
    if not np.isfinite(rate) or rate < 0:
        raise ValueError("Invalid terminal escape rate")
    fit = head["rate"]
    if fit is None or rate == 0:
        return calibration.inventory(
            head["inventory"], field.energy, field.reserve
        ), False
    change = rate / (fit["a"] + fit["b"] * rate)
    return float(
        np.clip(field.reserve + change, max(field.energy - 1, 0), field.energy)
    ), True


def prepare(source: np.ndarray, capacity: np.ndarray) -> tuple[network.Field, float]:
    """Compute all extended 384-direction inputs and the terminal escape rate."""
    maps = ordered.encode(
        source,
        capacity,
        directions=384,
        periods=8,
        min_fraction=FRACTION,
        extended=True,
    )
    return ordered.from_maps(source, capacity, maps), float(
        maps[1][12].mean(dtype=float)
    )


def _views(field: network.Field) -> tuple[network.Field, network.Field]:
    """Share the 28 standard and nine face descriptors between both designs."""
    if field.features.shape != (len(field.ids), network.COLUMNS + 6):
        raise ValueError("Expected extended ordered features")
    common = network.with_neighbors(
        replace(field, features=field.features[:, : network.COLUMNS])
    )
    extended = replace(
        field,
        features=np.column_stack(
            (common.features, field.features[:, network.COLUMNS :])
        ),
    )
    return common, extended


def fit(samples: list, *, steps: int = 3000) -> dict:
    """Train a scalar inventory and three MLPs using training labels alone.

    Parameters
    ----------
    samples : list
        Pairs of source-only states indexed by direction count and one
        co-registered reference xHI per training field.
    steps : int
        AdamW steps per residual head with matched random cell batches.
    """
    points, rows, rates = [], [], []
    for states, y in samples:
        f = states[384]
        if y.shape != f.base.shape:
            raise ValueError("Wrong reference geometry")
        reference = max(0.0, f.energy - 1 + np.mean(f.density * y))
        points.append((f.energy, f.reserve, reference))
        rates.append((states["rate"], reference - f.reserve))
        rows.append((*_views(f), y))
    head = {
        "schema": SCHEMA,
        "encoder": ordered.EXTENDED_SCHEMA,
        "min_fraction": FRACTION,
        "steps": steps,
        "inventory": calibration.fit_inventory(points),
        "rate": _fit_rate(rates),
    }
    for name in HEADS:
        group = [(small if name == "spatial37" else full, y) for small, full, y in rows]
        joint = (
            island_star_loss.sampler(group, weight=0.1)
            if name == "singleton43"
            else None
        )
        head[name] = neural.fit(
            [f.training_row(y) for f, y in group],
            steps=steps,
            columns=group[0][0].features.shape[1],
            extra_batch=joint,
        )
    return head


def _decode(head: dict, field: network.Field, rate: float, modes: tuple) -> dict:
    """Apply a positive inventory estimate, then the bounded mass projection."""
    small, full = _views(field)
    budget = calibration.inventory(head["inventory"], full.energy, full.reserve)
    result = {}
    if "raw384" in modes:
        result["raw384"] = network.project(full, full.base, full.reserve)
    if "reserve384" in modes or "guarded43" in modes:
        result["reserve384"] = network.project(full, full.base, budget)
    raw = {}
    for name, extras in zip(
        HEADS,
        (("rate37", "rate_blend"), ("rate43", "rate_blend"), ("guarded43",)),
        strict=True,
    ):
        if name in modes or set(extras).intersection(modes):
            f = small if name == "spatial37" else full
            raw[name] = network.residual(head[name], f)
            if name in modes or name == "singleton43":
                result[name] = network.project(f, raw[name], budget)
    if set(modes).intersection(RATES):
        amount, used = _rate_budget(head, full, rate)
        for name in RATES:
            if name not in modes:
                continue
            if name == "rate_blend":
                q = 0.5 * (raw["spatial37"] + raw["extended43"])
            else:
                q = raw["spatial37" if name == "rate37" else "extended43"]
            x, audit = network.project(full, q, amount)
            result[name] = (
                x,
                {**audit, "terminal_escape_rate": rate, "used_rate_fit": used},
            )
    if "guarded43" in modes:
        result["guarded43"] = calibration.guarded(
            full, result["reserve384"], result["singleton43"]
        )
    return result


def _check(head: dict) -> None:
    if (
        head.get("schema") != SCHEMA
        or head.get("encoder") != ordered.EXTENDED_SCHEMA
        or head.get("min_fraction") != FRACTION
    ):
        raise ValueError("Different ordered encoder or readout")


def predict_all(head: dict, states: dict) -> dict:
    """Evaluate the two angular controls and learned variants on the same IC."""
    _check(head)
    control = states[96]
    return {
        "raw96": network.project(control, control.base, control.reserve),
        **_decode(head, states[384], states["rate"], MODES),
    }


def predict(
    head: dict, source: np.ndarray, capacity: np.ndarray, *, mode: str = "rate_blend"
) -> tuple:
    """Evaluate one experimental L256 z=6.5 model on native inputs.

    Parameters
    ----------
    head : dict
        One trained ordered fold, loaded from its model JSON.
    source, capacity : ndarray
        Photon and hydrogen counts on matching 128-cubed grids.
    mode : str
        A named angular control or trained readout.

    Returns
    -------
    tuple
        Neutral fraction and accounting diagnostics.
    """
    _check(head)
    if source.shape != (128,) * 3 or mode not in MODES:
        raise ValueError("Expected L256 inputs and a supported ordered model")
    if mode == "raw96":
        f = ordered.prepare(source, capacity, directions=96, min_fraction=FRACTION)
        return network.project(f, f.base, f.reserve)
    f, rate = prepare(source, capacity)
    return _decode(head, f, rate, (mode,))[mode]
